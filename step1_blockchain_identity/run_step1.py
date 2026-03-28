"""
STEP 1: Blockchain-Based Device Identity Verification
------------------------------------------------------
Simulates Hyperledger Fabric:
  - Pre-registers devices with DeviceID (SHA-256) and initial trust score T0
  - Verifies each flow: DeviceID check + cryptographic signature check
  - Blocks ~50% of spoofed flows BEFORE ML runs
  - Outputs: verified_flows.csv  +  blockchain_ledger.csv
"""

import hashlib, random, json
import numpy as np
import pandas as pd

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

BENIGN_PATH = "../datasets/BenignTraffic.pcap.csv"
MITM_PATH   = "../datasets/MITM-ArpSpoofing.pcap.csv"
DNS_PATH    = "../datasets/DNS_Spoofing.pcap.csv"



SAMPLE_BENIGN = 90000
SAMPLE_SPOOF  = 10000

DEVICE_CLASSES = {
    0: ("ATM",            900),
    1: ("POS_Terminal",   800),
    2: ("IP_Camera",      750),
    3: ("EnvSensor",      700),
    4: ("Gateway",        850),
    5: ("Laptop",         750),
    6: ("Mobile",         500),
}

import glob

def load_folder(path, label, n_sample):
    df = pd.read_csv(path)
    df["binary_label"] = label

    if n_sample and n_sample < len(df):
        df = df.sample(n=n_sample, random_state=42)
    return df


import os
print("Loading raw data...")
df_b = load_folder(BENIGN_PATH, 0, SAMPLE_BENIGN)
df_m = load_folder(MITM_PATH,   1, SAMPLE_SPOOF // 2)
df_d = load_folder(DNS_PATH,    1, SAMPLE_SPOOF // 2)
df   = pd.concat([df_b, df_m, df_d], ignore_index=True).reset_index(drop=True)
print(f"Total flows: {len(df):,}  |  Benign: {(df.binary_label==0).sum():,}  Spoofed: {(df.binary_label==1).sum():,}")

# ── BLOCKCHAIN: DEVICE REGISTRY ─────────────────────────────
def make_device_id(mac, firmware, pubkey):
    raw = f"{mac}:{firmware}:{pubkey}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]

# Register 7 device types on-chain
blockchain_registry = {}
for cls_id, (cls_name, t0) in DEVICE_CLASSES.items():
    mac      = f"AA:BB:CC:DD:{cls_id:02X}:00"
    firmware = f"v1.{cls_id}"
    pubkey   = f"pubkey_{cls_name}"
    did      = make_device_id(mac, firmware, pubkey)
    blockchain_registry[did] = {
        "device_class":  cls_name,
        "class_id":      cls_id,
        "trust_score":   t0,
        "registered":    True,
    }

trusted_ids = list(blockchain_registry.keys())
print(f"\nBlockchain: {len(trusted_ids)} devices pre-registered")

# ── ASSIGN DEVICE IDs TO FLOWS ───────────────────────────────
# Benign flows → randomly assigned to one of 7 registered devices
# Spoofed flows → 50% assigned valid ID (replayed token), 50% unregistered
n = len(df)
device_ids    = []
trust_scores  = []
sig_valid     = []

for i, row in df.iterrows():
    if row["binary_label"] == 0:
        # Legitimate device
        did = random.choice(trusted_ids)
        ts  = blockchain_registry[did]["trust_score"]
        sig = True
    else:
        # Spoofed device — 50% replay valid token, 50% fake ID
        if random.random() < 0.5:
            did = "FAKE_" + hashlib.sha256(str(i).encode()).hexdigest()[:12]
            ts  = 0
            sig = False   # signature mismatch → blocked at Step 1
        else:
            did = random.choice(trusted_ids)
            ts  = blockchain_registry[did]["trust_score"]
            sig = True    # replayed token → passes to ML

    device_ids.append(did)
    trust_scores.append(ts)
    sig_valid.append(sig)

df["device_id"]          = device_ids
df["trust_score_T"]      = trust_scores
df["sig_valid"]          = sig_valid

# ── IDENTITY FILTER ─────────────────────────────────────────
# Block flows where: (a) DeviceID not on-chain OR (b) signature invalid
df["id_on_chain"] = df["device_id"].apply(
    lambda d: d in blockchain_registry)

blocked  = df[~df["id_on_chain"] | ~df["sig_valid"]].copy()
verified = df[ df["id_on_chain"] &  df["sig_valid"]].copy()

blocked["block_reason"] = blocked.apply(
    lambda r: "invalid_id" if not r["id_on_chain"] else "sig_fail", axis=1)

spoofed_total   = (df["binary_label"] == 1).sum()
spoofed_blocked = (blocked["binary_label"] == 1).sum()
block_rate      = spoofed_blocked / spoofed_total * 100

print(f"\nIdentity Filter Results:")
print(f"  Total flows     : {len(df):,}")
print(f"  Blocked (pre-ML): {len(blocked):,}  ({block_rate:.1f}% of spoofed caught)")
print(f"  Passed to ML    : {len(verified):,}")

# ── LOG DENIAL TRANSACTIONS TO LEDGER ───────────────────────
ledger_entries = []
for _, row in blocked.iterrows():
    ledger_entries.append({
        "device_id":    row["device_id"],
        "verdict":      "DENY",
        "reason":       row["block_reason"],
        "true_label":   row["binary_label"],
    })

ledger_df = pd.DataFrame(ledger_entries)

# ── SAVE OUTPUTS ────────────────────────────────────────────
verified.to_csv("../outputs/step1_verified_flows.csv", index=False)
ledger_df.to_csv("../outputs/step1_blockchain_ledger_denials.csv", index=False)
with open("../outputs/step1_registry.json", "w") as f:
    json.dump(blockchain_registry, f, indent=2)

print(f"\n STEP 1 COMPLETE")
print(f"   → ../outputs/step1_verified_flows.csv        ({len(verified):,} flows)")
print(f"   → ../outputs/step1_blockchain_ledger_denials.csv ({len(ledger_df):,} blocked)")
print(f"   → ../outputs/step1_registry.json")
