// p1b_v2p.cc: p1b_v2.cc plus (1) a per-scenario random run (attack window differs per scenario, not only per seed)
// and (2) header-only packet captures at a single monitoring point for capture-point features (METHOD_PLAN D2).
//   --capture=none|server|gateway|both  server  = server-side device of the bottleneck link (after the queue; victim view)
//                                         gateway = every packet the router forwards to or from the server, written
//                                                   before the bottleneck queue (gateway view; IPv4 raw, DLT_RAW)
//   --snaplen=96                          bytes kept per packet (headers only)
//   --runFromScenario=1                   RngRun = hash(scenarioId) (0 = old behavior, RngRun = seed)
//   --queue=fqcodel|fifo100               fqcodel = ns-3.47 default, unchanged (FqCoDel root queue disc installed by
//                                                   Ipv4AddressHelper, device TxQueue DropTail 100 packets)
//                                         fifo100 = on every point-to-point device: FifoQueueDisc root of 100 packets,
//                                                   installed before address assignment (so no default disc is
//                                                   installed), and a device TxQueue of 1 packet (as CARD's
//                                                   card-pilot.cc bottleneck), so the FIFO disc is the buffer
//                                                   (author decision D8, 2026-11-23)
// Everything else is unchanged from p1b_v2.cc.
// p1b_v2.cc: NS3-DDoSBench v2 generator (Paper 1B revision, experiments/EXP08_v2_dataset.md).
//
// Derived from the released generator (hybrid_performance_attack.cc, kept unchanged) through
// sim/p1b_instrumented.cc. The window recording (RecordHybridWindow) is the instrumented one; what changed:
//   1. attack start drawn AFTER SetSeed, U[2, 6] s; attack duration U[3, 8] s; simulation 15 s (14 windows)  [G7]
//   2. each attacker starts at attack start + U[0, 1] s (ramp-up)                                            [G8]
//   3. benign TCP: besides the long BulkSend flows, Poisson arrivals of finite transfers per client
//      (Pareto sizes), each a new connection and a new flow                                                [G8]
//   4. benign UDP on dedicated nodes: TgaxVoipTraffic and TgaxVideoTraffic (custom bitrate U[0.5, 2] Mbps),
//      random start and stop                                                                                [R3, G2]
//   5. UDP attackers: per-node rate U[0.5, 1.5] x nominal; bursty on/off times exponential (0.2 / 0.3 s)     [R3]
//   6. SYN flood (attackKind=syn): bare TCP SYN segments through a raw IPv4 socket (protocol 6) from the
//      attacker's own address, one source port per attacker, so FlowMonitor records one flow per attacker (Q-b).
//      ns-3.47 cannot send a spoofed source through the routed raw-socket path (it asserts that the source belongs
//      to the node), and header-included sends bypass FlowMonitor; spoofing is therefore modelled at the server
//      (change 7).                                                                                           [C01]
//   7. server TCP sink with a half-open backlog (backlog entries, expiry halfOpenTimeout; ns-3.47 TCP has none).
//      A spoofed, random-port flood gives every SYN its own 4-tuple and never completes a handshake, so each
//      attack SYN takes one backlog entry until it expires, and the server does not fork or reply to it (the
//      SYN-ACKs it would send to spoofed addresses are not simulated). A legitimate SYN is accepted while the
//      backlog has room and refused when it is full; the client then retransmits it after its RTO.          [C01]
//   8. extra columns: application goodput, per-window loss/delay/jitter (as p1b_instrumented), attack_kind,
//      n_voip, n_video, src_role, attack_overlap; a per-scenario summary file                              [C04, C08]
//   9. label: attack iff the flow's client endpoint is an attacker node (role, as Eq. 13); server->attacker
//      flows would be attack flows (none occur: the server does not answer attack SYNs, change 7)          [G4]

#include "ns3/applications-module.h"
#include "ns3/traffic-control-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

using namespace ns3;

std::ofstream hybridFile;
Ptr<FlowMonitor> monitorPtr;
Ptr<Ipv4FlowClassifier> classifierPtr;

std::map<FlowId, uint64_t> lastTxBytes, lastRxBytes, lastAppRx;
std::map<FlowId, uint32_t> lastLostPackets, lastRxPackets;
std::map<FlowId, double> lastDelaySum, lastJitterSum;
std::map<std::tuple<uint32_t, uint16_t, uint16_t>, uint64_t> appRxBytes;
std::map<uint32_t, std::string> roleOf;      // address -> tcp_client | voip | video | attacker | server
Ipv4Address serverAddr;

double windowSize = 1.0;
double simTime = 15.0;
double attackStart = 3.0;
double attackStop = 8.0;

uint32_t gSeed = 1, gNTcp = 5, gNAttackers = 50, gPacketSize = 512, gNVoip = 3, gNVideo = 3;
uint16_t tcpPort = 5000, udpAttackPort = 6000, udpBgPort = 7000;
std::string gScenarioId = "p1b_v2_test", gAttackRate = "1Mbps", gAttackType = "constant", gAttackKind = "udp";
std::string gBottleneckRate = "50Mbps", gLinkDelay = "10ms", gSeverity = "medium";

void SinkRx(Ptr<const Packet> p, const Address& from, const Address& local)
{
    InetSocketAddress f = InetSocketAddress::ConvertFrom(from);
    InetSocketAddress l = InetSocketAddress::ConvertFrom(local);
    appRxBytes[std::make_tuple(f.GetIpv4().Get(), f.GetPort(), l.GetPort())] += p->GetSize();
}

// ---- change 6: SYN flood source -------------------------------------------------------------------------
class SynFloodApp : public Application
{
  public:
    void Setup(Ipv4Address dst, uint16_t dstPort, uint16_t srcPort, double pps, bool bursty)
    {
        m_dst = dst; m_dstPort = dstPort; m_srcPort = srcPort; m_interval = 1.0 / pps; m_bursty = bursty;
    }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), Ipv4RawSocketFactory::GetTypeId());
        m_socket->SetAttribute("Protocol", UintegerValue(6));
        m_on = true;
        m_onUntil = Simulator::Now().GetSeconds() + (m_bursty ? m_onTime->GetValue() : 1e9);
        m_uni = CreateObject<UniformRandomVariable>();
        m_event = Simulator::Schedule(Seconds(m_uni->GetValue(0, m_interval)), &SynFloodApp::Send, this);
    }
    void StopApplication() override
    {
        Simulator::Cancel(m_event);
        if (m_socket) { m_socket->Close(); }
    }
    void Send()
    {
        double now = Simulator::Now().GetSeconds();
        if (m_bursty && now >= m_onUntil)      // off period, then a new on period
        {
            double off = m_offTime->GetValue();
            m_onUntil = now + off + m_onTime->GetValue();
            m_event = Simulator::Schedule(Seconds(off), &SynFloodApp::Send, this);
            return;
        }
        TcpHeader h;
        h.SetSourcePort(m_srcPort);
        h.SetDestinationPort(m_dstPort);
        h.SetFlags(TcpHeader::SYN);
        h.SetSequenceNumber(SequenceNumber32(m_seq++));
        h.SetWindowSize(65535);
        Ptr<Packet> p = Create<Packet>();
        p->AddHeader(h);
        m_socket->SendTo(p, 0, InetSocketAddress(m_dst, 0));
        m_event = Simulator::Schedule(Seconds(m_interval), &SynFloodApp::Send, this);
    }

    Ptr<Socket> m_socket;
    Ipv4Address m_dst;
    uint16_t m_dstPort{0}, m_srcPort{0};
    double m_interval{0.01}, m_onUntil{0};
    bool m_bursty{false}, m_on{true};
    uint32_t m_seq{1000};
    EventId m_event;
    Ptr<UniformRandomVariable> m_uni;
    Ptr<ExponentialRandomVariable> m_onTime = CreateObjectWithAttributes<ExponentialRandomVariable>("Mean", DoubleValue(0.2));
    Ptr<ExponentialRandomVariable> m_offTime = CreateObjectWithAttributes<ExponentialRandomVariable>("Mean", DoubleValue(0.3));
};

// ---- change 7: server TCP sink with a half-open backlog ---------------------------------------------------
class BacklogTcpSink : public Application
{
  public:
    void Setup(uint16_t port, uint32_t backlog, double timeout) { m_port = port; m_backlog = backlog; m_timeout = timeout; }
    uint64_t acceptedLegit{0}, acceptedAttack{0}, refusedLegit{0}, refusedAttack{0}, established{0}, maxHalfOpen{0};

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), TcpSocketFactory::GetTypeId());
        m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port));
        m_socket->Listen();
        m_socket->SetAcceptCallback(MakeCallback(&BacklogTcpSink::Request, this),
                                    MakeCallback(&BacklogTcpSink::Accept, this));
    }
    void StopApplication() override { if (m_socket) { m_socket->Close(); } }
    static std::pair<uint32_t, uint32_t> Key(const Address& a)
    {
        InetSocketAddress s = InetSocketAddress::ConvertFrom(a);
        return {s.GetIpv4().Get(), s.GetPort()};
    }
    bool Request(Ptr<Socket>, const Address& from)
    {
        double now = Simulator::Now().GetSeconds();
        for (auto it = m_half.begin(); it != m_half.end();) { it = (it->second <= now) ? m_half.erase(it) : std::next(it); }
        auto k = Key(from);
        bool attack = roleOf.count(k.first) && roleOf[k.first] == "attacker";
        if (m_half.size() >= m_backlog)
        {
            (attack ? refusedAttack : refusedLegit)++;
            return false;
        }
        if (attack)        // change 7: one entry per attack SYN (distinct spoofed 4-tuple), no fork, no reply
        {
            m_half[{k.first, 0x10000u + m_attackSyn++}] = now + m_timeout;
            maxHalfOpen = std::max<uint64_t>(maxHalfOpen, m_half.size());
            acceptedAttack++;
            return false;
        }
        m_half[k] = now + m_timeout;
        maxHalfOpen = std::max<uint64_t>(maxHalfOpen, m_half.size());
        acceptedLegit++;
        return true;
    }
    void Accept(Ptr<Socket> s, const Address& from)
    {
        m_half.erase(Key(from));
        established++;
        s->SetRecvCallback(MakeCallback(&BacklogTcpSink::Read, this));
    }
    void Read(Ptr<Socket> s)
    {
        Address from, local;
        Ptr<Packet> p;
        while ((p = s->RecvFrom(from)))
        {
            if (p->GetSize() == 0) { break; }
            s->GetSockName(local);
            SinkRx(p, from, local);
        }
    }

    Ptr<Socket> m_socket;
    uint16_t m_port{5000};
    uint32_t m_backlog{128};
    double m_timeout{3.0};
    std::map<std::pair<uint32_t, uint32_t>, double> m_half;
    uint32_t m_attackSyn{0};
};

std::string GetPhase(double now)
{
    if (now <= attackStart) { return "pre_attack"; }
    if (now <= attackStop) { return "attack"; }
    return "post_attack";
}

void RecordHybridWindow()
{
    double now = Simulator::Now().GetSeconds();
    double windowStart = now - windowSize, windowEnd = now;
    std::string phase = GetPhase(now);
    double overlap = std::max(0.0, std::min(windowEnd, attackStop) - std::max(windowStart, attackStart)) / windowSize;

    monitorPtr->CheckForLostPackets();
    std::map<FlowId, FlowMonitor::FlowStats> stats = monitorPtr->GetFlowStats();
    for (auto const& flow : stats)
    {
        FlowId flowId = flow.first;
        FlowMonitor::FlowStats st = flow.second;
        Ipv4FlowClassifier::FiveTuple t = classifierPtr->FindFlow(flowId);

        uint64_t prevTx = lastTxBytes.count(flowId) ? lastTxBytes[flowId] : 0;
        uint64_t prevRx = lastRxBytes.count(flowId) ? lastRxBytes[flowId] : 0;
        uint32_t prevLost = lastLostPackets.count(flowId) ? lastLostPackets[flowId] : 0;
        uint64_t txWindow = st.txBytes - prevTx;
        uint64_t rxWindow = st.rxBytes - prevRx;
        uint32_t lostWindow = st.lostPackets - prevLost;
        double throughputMbps = (rxWindow * 8.0) / windowSize / 1000000.0;
        double tcpGoodputMbps = (t.protocol == 6) ? throughputMbps : 0.0;     // released definition, kept for comparison
        double packetLossRate = 0.0, delaySeconds = 0.0, jitterSeconds = 0.0;
        if (txWindow > 0)
        {
            packetLossRate = (double)lostWindow / ((double)lostWindow + (double)st.rxPackets + 1e-9);
        }
        if (st.rxPackets > 0)
        {
            delaySeconds = st.delaySum.GetSeconds() / st.rxPackets;
            jitterSeconds = st.jitterSum.GetSeconds() / st.rxPackets;
        }
        uint32_t prevRxPk = lastRxPackets.count(flowId) ? lastRxPackets[flowId] : 0;
        double prevDelay = lastDelaySum.count(flowId) ? lastDelaySum[flowId] : 0.0;
        double prevJitter = lastJitterSum.count(flowId) ? lastJitterSum[flowId] : 0.0;
        uint64_t prevApp = lastAppRx.count(flowId) ? lastAppRx[flowId] : 0;
        uint32_t rxPkWin = st.rxPackets - prevRxPk;
        auto key = std::make_tuple(t.sourceAddress.Get(), t.sourcePort, t.destinationPort);
        uint64_t appNow = appRxBytes.count(key) ? appRxBytes[key] : 0;
        uint64_t appWin = appNow - prevApp;
        double goodputAppMbps = (appWin * 8.0) / windowSize / 1000000.0;
        double lossWin = (lostWindow + rxPkWin) > 0 ? (double)lostWindow / ((double)lostWindow + (double)rxPkWin) : 0.0;
        double delayWin = rxPkWin > 0 ? (st.delaySum.GetSeconds() - prevDelay) / rxPkWin : 0.0;
        double jitterWin = rxPkWin > 0 ? (st.jitterSum.GetSeconds() - prevJitter) / rxPkWin : 0.0;

        std::string srcRole = roleOf.count(t.sourceAddress.Get()) ? roleOf[t.sourceAddress.Get()] : "other";
        std::string dstRole = roleOf.count(t.destinationAddress.Get()) ? roleOf[t.destinationAddress.Get()] : "other";
        std::string client = (srcRole == "server") ? dstRole : srcRole;          // change 9
        int attackFlag = (client == "attacker") ? 1 : 0;
        std::string protocol = t.protocol == 6 ? "TCP" : (t.protocol == 17 ? "UDP" : "OTHER");
        std::string label = attackFlag ? "attack" : "normal";
        std::string severity = attackFlag ? gSeverity : "normal";

        hybridFile << gScenarioId << "," << gSeed << "," << gNTcp << "," << gNAttackers << "," << gAttackRate << ","
                   << gAttackType << ",random," << attackStart << "," << attackStop << "," << gBottleneckRate << ","
                   << gLinkDelay << "," << gPacketSize << "," << flowId << "," << protocol << "," << t.sourceAddress
                   << "," << t.destinationAddress << "," << t.sourcePort << "," << t.destinationPort << ","
                   << windowStart << "," << windowEnd << "," << txWindow << "," << rxWindow << "," << throughputMbps
                   << "," << lostWindow << "," << windowSize << "," << tcpGoodputMbps << "," << packetLossRate << ","
                   << delaySeconds << "," << jitterSeconds << "," << attackFlag << "," << phase << "," << label << ","
                   << severity << "," << appWin << "," << goodputAppMbps << "," << rxPkWin << "," << lossWin << ","
                   << delayWin << "," << jitterWin << "," << gAttackKind << "," << gNVoip << "," << gNVideo << ","
                   << srcRole << "," << overlap << "\n";

        lastTxBytes[flowId] = st.txBytes;
        lastRxBytes[flowId] = st.rxBytes;
        lastLostPackets[flowId] = st.lostPackets;
        lastRxPackets[flowId] = st.rxPackets;
        lastDelaySum[flowId] = st.delaySum.GetSeconds();
        lastJitterSum[flowId] = st.jitterSum.GetSeconds();
        lastAppRx[flowId] = appNow;
    }
    if (now + windowSize <= simTime) { Simulator::Schedule(Seconds(windowSize), &RecordHybridWindow); }
}

Ptr<PcapFileWrapper> gGatewayPcap;
Ipv4Address gServerAddrForPcap;

// router forwards a packet: write it with its IPv4 header if it goes to or comes from the server (before the queue)
void GatewaySniff(const Ipv4Header& h, Ptr<const Packet> p, uint32_t)
{
    if (h.GetDestination() != gServerAddrForPcap && h.GetSource() != gServerAddrForPcap) { return; }
    Ptr<Packet> c = p->Copy();
    c->AddHeader(h);
    gGatewayPcap->Write(Simulator::Now(), c);
}

int main(int argc, char* argv[])
{
    uint32_t nTcp = 5, nAttackers = 50, seed = 1, packetSize = 512, nVoip = 3, nVideo = 3, backlog = 128;
    double synPps = 100, transferRate = 0.3, halfOpenTimeout = 3.0;
    std::string scenarioId = "p1b_v2_test", attackRate = "1Mbps", attackType = "constant", attackKind = "udp";
    std::string bottleneckRate = "50Mbps", linkDelay = "10ms";
    std::string capture = "none";
    uint32_t snaplen = 96;
    bool runFromScenario = true;
    std::string queue = "fqcodel";

    CommandLine cmd;
    cmd.AddValue("nTcp", "Number of TCP clients", nTcp);
    cmd.AddValue("nAttackers", "Number of attackers", nAttackers);
    cmd.AddValue("attackKind", "udp or syn", attackKind);
    cmd.AddValue("attackRate", "UDP attack rate per attacker (nominal; per-node rate U[0.5,1.5] x nominal)", attackRate);
    cmd.AddValue("synPps", "SYN segments per second per attacker (attackKind=syn)", synPps);
    cmd.AddValue("attackType", "constant or bursty", attackType);
    cmd.AddValue("packetSize", "UDP attack packet size", packetSize);
    cmd.AddValue("nVoip", "Benign VoIP nodes", nVoip);
    cmd.AddValue("nVideo", "Benign video nodes", nVideo);
    cmd.AddValue("transferRate", "Poisson arrivals of finite TCP transfers per client per second", transferRate);
    cmd.AddValue("backlog", "Server half-open backlog", backlog);
    cmd.AddValue("halfOpenTimeout", "Seconds before a half-open entry expires", halfOpenTimeout);
    cmd.AddValue("seed", "Simulation seed", seed);
    cmd.AddValue("scenarioId", "Scenario ID", scenarioId);
    cmd.AddValue("bottleneckRate", "Router-server bandwidth", bottleneckRate);
    cmd.AddValue("linkDelay", "Link delay", linkDelay);
    cmd.AddValue("capture", "none, server, gateway or both", capture);
    cmd.AddValue("snaplen", "Bytes kept per captured packet", snaplen);
    cmd.AddValue("runFromScenario", "RngRun from a hash of scenarioId (1) or the seed (0)", runFromScenario);
    cmd.AddValue("queue", "fqcodel (ns-3.47 default) or fifo100 (FIFO disc 100 packets, device queue 1 packet)", queue);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_UNLESS(attackKind == "udp" || attackKind == "syn", "attackKind must be udp or syn");
    NS_ABORT_MSG_UNLESS(queue == "fqcodel" || queue == "fifo100", "queue must be fqcodel or fifo100");
    const bool fifo = queue == "fifo100";

    gSeed = seed; gNTcp = nTcp; gNAttackers = nAttackers; gScenarioId = scenarioId; gAttackType = attackType;
    gAttackKind = attackKind; gBottleneckRate = bottleneckRate; gLinkDelay = linkDelay; gNVoip = nVoip; gNVideo = nVideo;
    gPacketSize = attackKind == "udp" ? packetSize : 40;
    std::ostringstream rateLabel;
    if (attackKind == "udp") { rateLabel << attackRate; } else { rateLabel << synPps << "pps"; }
    gAttackRate = rateLabel.str();
    gSeverity = nAttackers <= 50 ? "medium" : (nAttackers <= 100 ? "high" : "very_high");

    RngSeedManager::SetSeed(seed);
    uint64_t run = seed;
    if (runFromScenario)
    {
        uint64_t h = 1469598103934665603ULL;   // FNV-1a over the scenario id: stable across builds and machines
        for (char c : scenarioId) { h ^= (unsigned char)c; h *= 1099511628211ULL; }
        run = 1 + (h % 1000000000ULL);
    }
    RngSeedManager::SetRun(run);
    // change 1: drawn after SetSeed, so every seed gets its own start and duration
    Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
    attackStart = u->GetValue(2.0, 6.0);
    attackStop = std::min(attackStart + u->GetValue(3.0, 8.0), simTime - 1.0);

    NodeContainer tcpClients, attackers, voipNodes, videoNodes;
    tcpClients.Create(nTcp);
    attackers.Create(nAttackers);
    voipNodes.Create(nVoip);
    videoNodes.Create(nVideo);
    Ptr<Node> router = CreateObject<Node>();
    Ptr<Node> server = CreateObject<Node>();
    NodeContainer allNodes(tcpClients, attackers, voipNodes, videoNodes);
    allNodes.Add(router);
    allNodes.Add(server);
    InternetStackHelper stack;
    stack.Install(allNodes);

    PointToPointHelper accessLink, bottleneckLink;
    accessLink.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
    accessLink.SetChannelAttribute("Delay", StringValue(linkDelay));
    bottleneckLink.SetDeviceAttribute("DataRate", StringValue(bottleneckRate));
    bottleneckLink.SetChannelAttribute("Delay", StringValue(linkDelay));
    TrafficControlHelper fifoTch;
    if (fifo)
    {
        accessLink.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("1p"));
        bottleneckLink.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("1p"));
        fifoTch.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize", StringValue("100p"));
    }

    Ipv4AddressHelper address;
    uint32_t subnetId = 1;
    auto attach = [&](Ptr<Node> n, const std::string& role) {
        NetDeviceContainer dev = accessLink.Install(NodeContainer(n, router));
        if (fifo) { fifoTch.Install(dev); }   // before Assign, which installs FqCoDel only on devices without a root disc
        uint32_t second = 10 + (subnetId / 250), third = 1 + (subnetId % 250);
        subnetId++;
        std::ostringstream subnet;
        subnet << "10." << second << "." << third << ".0";
        address.SetBase(subnet.str().c_str(), "255.255.255.0");
        Ipv4InterfaceContainer ifc = address.Assign(dev);
        roleOf[ifc.GetAddress(0).Get()] = role;
    };
    for (uint32_t i = 0; i < nTcp; i++) { attach(tcpClients.Get(i), "tcp_client"); }
    for (uint32_t i = 0; i < nVoip; i++) { attach(voipNodes.Get(i), "voip"); }
    for (uint32_t i = 0; i < nVideo; i++) { attach(videoNodes.Get(i), "video"); }
    for (uint32_t i = 0; i < nAttackers; i++) { attach(attackers.Get(i), "attacker"); }
    NetDeviceContainer rsDev = bottleneckLink.Install(NodeContainer(router, server));
    if (fifo) { fifoTch.Install(rsDev); }
    address.SetBase("10.2.1.0", "255.255.255.0");
    Ipv4InterfaceContainer serverIface = address.Assign(rsDev);
    serverAddr = serverIface.GetAddress(1);
    roleOf[serverAddr.Get()] = "server";
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // header-only captures at one monitoring point (D2)
    if (capture == "server" || capture == "both")
    {
        PcapHelper ph;
        Ptr<PcapFileWrapper> f = ph.CreateFile("results/" + scenarioId + "_server.pcap", std::ios::out,
                                               PcapHelper::DLT_PPP, snaplen);
        ph.HookDefaultSink<PointToPointNetDevice>(DynamicCast<PointToPointNetDevice>(rsDev.Get(1)), "PromiscSniffer", f);
    }
    if (capture == "gateway" || capture == "both")
    {
        PcapHelper ph;
        gGatewayPcap = ph.CreateFile("results/" + scenarioId + "_gateway.pcap", std::ios::out, PcapHelper::DLT_RAW,
                                     snaplen);
        gServerAddrForPcap = serverAddr;
        router->GetObject<Ipv4L3Protocol>()->TraceConnectWithoutContext("UnicastForward", MakeCallback(&GatewaySniff));
    }

    // sinks (change 7 for TCP)
    Ptr<BacklogTcpSink> tcpSink = CreateObject<BacklogTcpSink>();
    tcpSink->Setup(tcpPort, backlog, halfOpenTimeout);
    server->AddApplication(tcpSink);
    tcpSink->SetStartTime(Seconds(0.0));
    tcpSink->SetStopTime(Seconds(simTime));
    for (uint16_t port : {udpAttackPort, udpBgPort})
    {
        PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
        ApplicationContainer a = sink.Install(server);
        a.Start(Seconds(0.0));
        a.Stop(Seconds(simTime));
        a.Get(0)->TraceConnectWithoutContext("RxWithAddresses", MakeCallback(&SinkRx));
    }

    // benign TCP: long BulkSend flows and background OnOff flows as released, plus Poisson transfers (change 3)
    Ptr<UniformRandomVariable> tcpStart = CreateObject<UniformRandomVariable>();
    for (uint32_t i = 0; i < nTcp; i++)
    {
        BulkSendHelper bulk("ns3::TcpSocketFactory", InetSocketAddress(serverAddr, tcpPort));
        bulk.SetAttribute("MaxBytes", UintegerValue(0));
        ApplicationContainer a = bulk.Install(tcpClients.Get(i));
        a.Start(Seconds(tcpStart->GetValue(0.5, 2.5)));
        a.Stop(Seconds(simTime));
    }
    for (uint32_t i = 0; i < std::min(nTcp, (uint32_t)3); i++)
    {
        OnOffHelper bg("ns3::TcpSocketFactory", InetSocketAddress(serverAddr, tcpPort));
        bg.SetAttribute("DataRate", StringValue("200Kbps"));
        bg.SetAttribute("PacketSize", UintegerValue(512));
        bg.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
        bg.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
        ApplicationContainer a = bg.Install(tcpClients.Get(i));
        a.Start(Seconds(0.2 + i * 0.3));
        a.Stop(Seconds(simTime));
    }
    Ptr<ExponentialRandomVariable> gap = CreateObjectWithAttributes<ExponentialRandomVariable>("Mean", DoubleValue(1.0 / transferRate));
    Ptr<ParetoRandomVariable> size = CreateObjectWithAttributes<ParetoRandomVariable>(
        "Scale", DoubleValue(20000), "Shape", DoubleValue(1.2), "Bound", DoubleValue(2000000));
    uint32_t nTransfers = 0;
    for (uint32_t i = 0; i < nTcp; i++)
    {
        for (double t = gap->GetValue(); t < simTime - 1.0; t += gap->GetValue())
        {
            BulkSendHelper tr("ns3::TcpSocketFactory", InetSocketAddress(serverAddr, tcpPort));
            tr.SetAttribute("MaxBytes", UintegerValue((uint64_t)size->GetValue()));
            ApplicationContainer a = tr.Install(tcpClients.Get(i));
            a.Start(Seconds(t));
            a.Stop(Seconds(simTime));
            nTransfers++;
        }
    }

    // benign UDP on dedicated nodes (change 4)
    Ptr<UniformRandomVariable> bgT = CreateObject<UniformRandomVariable>();
    auto startStop = [&](ApplicationContainer a) {
        double s = bgT->GetValue(0.0, 10.0);
        a.Start(Seconds(s));
        a.Stop(Seconds(std::min(simTime, s + bgT->GetValue(3.0, 15.0))));
    };
    for (uint32_t i = 0; i < nVoip; i++)
    {
        Ptr<TgaxVoipTraffic> app = CreateObjectWithAttributes<TgaxVoipTraffic>(
            "Protocol", TypeIdValue(UdpSocketFactory::GetTypeId()),
            "Remote", AddressValue(InetSocketAddress(serverAddr, udpBgPort)));
        voipNodes.Get(i)->AddApplication(app);
        startStop(ApplicationContainer(app));
    }
    for (uint32_t i = 0; i < nVideo; i++)
    {
        std::ostringstream br;
        br << (uint64_t)(bgT->GetValue(0.5, 2.0) * 1e6) << "bps";
        Ptr<TgaxVideoTraffic> app = CreateObjectWithAttributes<TgaxVideoTraffic>(
            "Protocol", TypeIdValue(UdpSocketFactory::GetTypeId()),
            "Remote", AddressValue(InetSocketAddress(serverAddr, udpBgPort)),
            "CustomVideoBitRate", DataRateValue(DataRate(br.str())));
        videoNodes.Get(i)->AddApplication(app);
        startStop(ApplicationContainer(app));
    }

    // attackers (changes 2, 5, 6)
    Ptr<UniformRandomVariable> atk = CreateObject<UniformRandomVariable>();
    bool bursty = attackType == "bursty";
    for (uint32_t i = 0; i < nAttackers; i++)
    {
        double s = attackStart + atk->GetValue(0.0, 1.0);
        Ptr<Application> app;
        if (attackKind == "udp")
        {
            OnOffHelper udp("ns3::UdpSocketFactory", InetSocketAddress(serverAddr, udpAttackPort));
            uint64_t bps = (uint64_t)(DataRate(attackRate).GetBitRate() * atk->GetValue(0.5, 1.5));
            udp.SetAttribute("DataRate", DataRateValue(DataRate(bps)));
            udp.SetAttribute("PacketSize", UintegerValue(packetSize));
            udp.SetAttribute("OnTime", StringValue(bursty ? "ns3::ExponentialRandomVariable[Mean=0.2]"
                                                          : "ns3::ConstantRandomVariable[Constant=1]"));
            udp.SetAttribute("OffTime", StringValue(bursty ? "ns3::ExponentialRandomVariable[Mean=0.3]"
                                                           : "ns3::ConstantRandomVariable[Constant=0]"));
            app = udp.Install(attackers.Get(i)).Get(0);
        }
        else
        {
            Ptr<SynFloodApp> syn = CreateObject<SynFloodApp>();
            syn->Setup(serverAddr, tcpPort, (uint16_t)(20000 + (i % 40000)), synPps * atk->GetValue(0.5, 1.5), bursty);
            attackers.Get(i)->AddApplication(syn);
            app = syn;
        }
        app->SetStartTime(Seconds(s));
        app->SetStopTime(Seconds(std::max(s, attackStop)));
    }

    FlowMonitorHelper flowmon;
    monitorPtr = flowmon.InstallAll();
    classifierPtr = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());

    hybridFile.open("results/" + scenarioId + "_hybrid_windows.csv");
    hybridFile << "scenario_id,seed,n_tcp,n_attackers,attack_rate,attack_type,attack_duration,attack_start,attack_stop,"
                  "bandwidth,delay,packet_size,flow_id,protocol,src_ip,dst_ip,src_port,dst_port,window_start,window_end,"
                  "tx_bytes_window,rx_bytes_window,throughput_mbps,lost_packets_window,duration_seconds,tcp_goodput_mbps,"
                  "packet_loss_rate,delay_seconds,jitter_seconds,attack_flag,phase,label,severity,app_rx_bytes_window,"
                  "goodput_app_mbps,rx_packets_window,loss_win,delay_win_s,jitter_win_s,attack_kind,n_voip,n_video,"
                  "src_role,attack_overlap\n";
    Simulator::Schedule(Seconds(windowSize), &RecordHybridWindow);
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();
    hybridFile.close();

    std::ofstream summary("results/" + scenarioId + "_summary.csv");
    summary << "scenario_id,seed,attack_kind,n_tcp,n_attackers,attack_rate,attack_type,packet_size,n_voip,n_video,"
               "attack_start,attack_stop,n_transfers,syn_accepted_legit,syn_refused_legit,syn_accepted_attack,"
               "syn_refused_attack,established,max_half_open,backlog,half_open_timeout,queue\n"
            << scenarioId << "," << seed << "," << attackKind << "," << nTcp << "," << nAttackers << "," << gAttackRate
            << "," << attackType << "," << gPacketSize << "," << nVoip << "," << nVideo << "," << attackStart << ","
            << attackStop << "," << nTransfers << "," << tcpSink->acceptedLegit << "," << tcpSink->refusedLegit << ","
            << tcpSink->acceptedAttack << "," << tcpSink->refusedAttack << "," << tcpSink->established << ","
            << tcpSink->maxHalfOpen << "," << backlog << "," << halfOpenTimeout << "," << queue << "\n";
    summary.close();
    Simulator::Destroy();
    std::cout << "v2 scenario written: results/" << scenarioId << "_hybrid_windows.csv" << std::endl;
    return 0;
}
