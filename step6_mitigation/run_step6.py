"""
STEP 6: Blockchain Smart Contract Mitigation Cascade (5 Tiers)
---------------------------------------------------------------
INPUT : step5_categories.csv, step4_blockchain_verdicts.csv
OUTPUT: step6_mitigation_log.csv  (all 5 tiers per DENY)
        step6_trust_zeroed.csv    (T2: zeroed devices)
        step6_peer_alerts.csv     (T3: broadcast alerts)
        step6_forensics_ledger.csv (T4: PCI DSS log)
        step6_soc_reports.json    (T5: SOC dispatch)
"""

import pandas as pd
import json
from datetime import datetime

print("Loading Step 4 and Step 5 outputs...")
verdicts = pd.read_csv("../outputs/step4_blockchain_verdicts.csv")
cats     = pd.read_csv("../outputs/step5_categories.csv")

deny_flows = verdicts[verdicts["verdict"] == "DENY"].copy()
print(f"Flows requiring mitigation: {len(deny_flows):,}")

mitigation_log    = []
trust_zeroed      = []
peer_alerts       = []
forensics_ledger  = []
soc_reports       = []
ts_now            = datetime.utcnow().isoformat()

for _, row in deny_flows.iterrows():
    fid = row["flow_idx"]
    did = f"DEV_{fid % 7:03d}"   # simulated DeviceID

    # T1 — Port Isolation (gateway drops packets)
    mitigation_log.append({"flow_idx": fid, "tier": "T1",
        "action": "Port Isolation", "detail": f"DROP all packets from {did}"})

    # T2 — Trust Score Zeroing (on-chain state update)
    trust_zeroed.append({"device_id": did, "trust_score_before": row["T"],
                          "trust_score_after": 0, "timestamp": ts_now})
    mitigation_log.append({"flow_idx": fid, "tier": "T2",
        "action": "Trust Score Zero", "detail": f"T[{did}] <- 0 on-chain"})

    # T3 — Adjacent Device Alert (smart contract broadcast ~50ms)
    peer_alerts.append({"blacklisted_device_id": did,
                         "broadcast_latency_ms": 50, "timestamp": ts_now})
    mitigation_log.append({"flow_idx": fid, "tier": "T3",
        "action": "Peer Alert", "detail": f"Broadcast {did} to all Fabric nodes"})

    # T4 — Immutable Forensics Ledger Entry (PCI DSS Req 10)
    forensics_ledger.append({
        "device_id": did, "timestamp": ts_now,
        "S": row["S"], "theta_star": row["theta_star"],
        "verdict": "DENY", "true_label": row["true_label"],
        "pci_dss": "Requirement_10", "iso_iec": "27400"
    })
    mitigation_log.append({"flow_idx": fid, "tier": "T4",
        "action": "Forensics Ledger", "detail": "Signed timestamped tx appended"})

    # T5 — SOC Forensic Dispatch (JSON report)
    soc_reports.append({
        "incident_id":  f"INC_{fid:06d}",
        "device_id":    did,
        "risk_score":   row["S"],
        "threshold":    row["theta_star"],
        "verdict":      "DENY",
        "timestamp":    ts_now,
        "chain_custody": f"ledger_tx_{fid}"
    })
    mitigation_log.append({"flow_idx": fid, "tier": "T5",
        "action": "SOC Dispatch", "detail": "JSON forensic report sent to SOC"})

# ── SAVE ────────────────────────────────────────────────────
pd.DataFrame(mitigation_log).to_csv("../outputs/step6_mitigation_log.csv", index=False)
pd.DataFrame(trust_zeroed).to_csv("../outputs/step6_trust_zeroed.csv", index=False)
pd.DataFrame(peer_alerts).to_csv("../outputs/step6_peer_alerts.csv", index=False)
pd.DataFrame(forensics_ledger).to_csv("../outputs/step6_forensics_ledger.csv", index=False)
with open("../outputs/step6_soc_reports.json", "w") as f:
    json.dump(soc_reports[:10], f, indent=2)  # save first 10 as sample

print(f"\nMitigation summary:")
print(f"  T1 Port Isolations  : {len(deny_flows):,}")
print(f"  T2 Trust Zeroed     : {len(trust_zeroed):,}")
print(f"  T3 Peer Alerts      : {len(peer_alerts):,}")
print(f"  T4 Forensics Entries: {len(forensics_ledger):,}")
print(f"  T5 SOC Reports      : {len(soc_reports):,}")
print(f"\n STEP 6 COMPLETE")
print(f"   → ../outputs/step6_mitigation_log.csv")
print(f"   → ../outputs/step6_forensics_ledger.csv")
print(f"   → ../outputs/step6_soc_reports.json")
