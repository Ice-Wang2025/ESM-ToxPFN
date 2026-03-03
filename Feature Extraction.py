import os
import sys
import math
import warnings
import argparse
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

# Users should modify the input file path here
INPUT_DATA_PATH = r"YOUR_INPUT_FILE.xlsx"
OUTPUT_DATA_PATH = r"Result_Features_Aligned.xlsx"

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    _BIOPYTHON_AVAILABLE = True
except Exception:
    _BIOPYTHON_AVAILABLE = False

AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA20)

def clean_sequence(seq: str) -> str:
    if not isinstance(seq, str):
        return ""
    s = seq.strip().upper()
    return "".join([ch for ch in s if ch in AA_SET])

def aac(seq: str) -> Dict[str, float]:
    seq = clean_sequence(seq)
    L = len(seq)
    counts = {aa: 0 for aa in AA20}
    for ch in seq:
        counts[ch] += 1
    if L > 0:
        return {f"AAC_{aa}": counts[aa] / L for aa in AA20}
    else:
        return {f"AAC_{aa}": 0.0 for aa in AA20}

def dpc(seq: str) -> Dict[str, float]:
    seq = clean_sequence(seq)
    L = len(seq)
    keys = [f"DPC_{a}{b}" for a in AA20 for b in AA20]
    counts = {k: 0 for k in keys}
    if L < 2:
        return {k: 0.0 for k in keys}
    total = L - 1
    for i in range(L - 1):
        a, b = seq[i], seq[i + 1]
        counts[f"DPC_{a}{b}"] += 1
    return {k: counts[k] / total for k in keys}

def gravy(seq: str) -> Dict[str, float]:
    seq = clean_sequence(seq)
    if not seq:
        return {"GRAVY": 0.0}
    if _BIOPYTHON_AVAILABLE:
        try:
            pa = ProteinAnalysis(seq)
            return {"GRAVY": float(pa.gravy())}
        except Exception:
            pass
    kd = {
        'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8,
        'G': -0.4, 'T': -0.7, 'S': -0.8, 'W': -0.9, 'Y': -1.3, 'P': -1.6,
        'H': -3.2, 'E': -3.5, 'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5
    }
    vals = [kd.get(ch, 0.0) for ch in seq]
    return {"GRAVY": float(np.mean(vals)) if vals else 0.0}

def net_charge(seq: str, pH: float = 7.0) -> Dict[str, float]:
    seq = clean_sequence(seq)
    if not seq:
        return {"NetCharge": 0.0}
    if _BIOPYTHON_AVAILABLE:
        try:
            pa = ProteinAnalysis(seq)
            return {"NetCharge": float(pa.charge_at_pH(pH))}
        except Exception:
            pass
    pka = {"K": 10.5, "R": 12.5, "H": 6.0, "D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1}
    counts = {aa: seq.count(aa) for aa in pka}
    pos = counts["K"] * (1 / (1 + 10 ** (pH - pka["K"]))) + \
          counts["R"] * (1 / (1 + 10 ** (pH - pka["R"]))) + \
          counts["H"] * (1 / (1 + 10 ** (pH - pka["H"])))
    neg = counts["D"] * (1 / (1 + 10 ** (pka["D"] - pH))) + \
          counts["E"] * (1 / (1 + 10 ** (pka["E"] - pH))) + \
          counts["C"] * (1 / (1 + 10 ** (pka["C"] - pH))) + \
          counts["Y"] * (1 / (1 + 10 ** (pka["Y"] - pH)))
    return {"NetCharge": float(pos - neg)}

def isoelectric_point(seq: str) -> Dict[str, float]:
    seq = clean_sequence(seq)
    if not seq:
        return {"pI": 0.0}
    if _BIOPYTHON_AVAILABLE:
        try:
            pa = ProteinAnalysis(seq)
            return {"pI": float(pa.isoelectric_point())}
        except Exception:
            pass
    lo, hi = 0.0, 14.0
    for _ in range(30):
        mid = (lo + hi) / 2
        nc = net_charge(seq, mid)["NetCharge"]
        if nc > 0:
            lo = mid
        else:
            hi = mid
    return {"pI": (lo + hi) / 2}

def instability_index(seq: str) -> Dict[str, float]:
    seq = clean_sequence(seq)
    if not seq:
        return {"InstabilityIndex": 0.0}
    if _BIOPYTHON_AVAILABLE:
        try:
            pa = ProteinAnalysis(seq)
            return {"InstabilityIndex": float(pa.instability_index())}
        except Exception:
            pass
    return {"InstabilityIndex": 0.0}

def terminal_aac(seq: str, n_len: int = 5, c_len: int = 5) -> Dict[str, float]:
    seq = clean_sequence(seq)
    n_seg = seq[:n_len]
    c_seg = seq[-c_len:] if c_len > 0 else ""
    nL = len(n_seg)
    cL = len(c_seg)
    n_counts = {aa: 0 for aa in AA20}
    c_counts = {aa: 0 for aa in AA20}
    for ch in n_seg:
        n_counts[ch] += 1
    for ch in c_seg:
        c_counts[ch] += 1
    feat = {}
    for aa in AA20:
        feat[f"N5AAC_{aa}"] = (n_counts[aa] / nL) if nL > 0 else 0.0
        feat[f"C5AAC_{aa}"] = (c_counts[aa] / cL) if cL > 0 else 0.0
    return feat

def k_saap(seq: str, ks: Tuple[int, ...] = (1, 2)) -> Dict[str, float]:
    seq = clean_sequence(seq)
    L = len(seq)
    feat = {}
    for k in ks:
        keys = [f"SAAP_k{k}_{a}{b}" for a in AA20 for b in AA20]
        counts = {key: 0 for key in keys}
        total = max(0, L - (k + 1))
        if total > 0:
            for i in range(L - (k + 1)):
                a, b = seq[i], seq[i + k + 1]
                counts[f"SAAP_k{k}_{a}{b}"] += 1
            for key in keys:
                feat[key] = counts[key] / total
        else:
            for key in keys:
                feat[key] = 0.0
    return feat

class ESMEmbedder:
    def __init__(self, model_name: str = "esm2_t33_650M_UR50D") -> None:
        self.model_name = model_name
        self.model = None
        self.alphabet = None
        self.batch_converter = None
        self.dim = 1280
        self.device = "cpu"

    def _load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            import esm
        except Exception as e:
            raise RuntimeError("Torch or ESM is not installed") from e
        self.device = "cuda" if (hasattr(torch, 'cuda') and torch.cuda.is_available()) else "cpu"
        pretrained = getattr(esm.pretrained, self.model_name, None)
        if pretrained is None:
            try:
                self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            except Exception as e:
                raise RuntimeError("Failed to load ESM model") from e
        else:
            try:
                self.model, self.alphabet = pretrained()
            except Exception as e:
                raise RuntimeError("Failed to load ESM model") from e
        self.batch_converter = self.alphabet.get_batch_converter()
        self.model.eval()
        self.model.to(self.device)

    def embed_batch(self, seqs: List[str], batch_size: int = 8, layer: int = 33) -> np.ndarray:
        self._load()
        import torch
        max_len = 1022
        proc_seqs = [clean_sequence(s)[:max_len] for s in seqs]
        reps = []
        with torch.no_grad():
            for i in range(0, len(proc_seqs), batch_size):
                batch = proc_seqs[i:i + batch_size]
                data = [(str(j), s) for j, s in enumerate(batch)]
                _, _, tokens = self.batch_converter(data)
                tokens = tokens.to(self.device)
                out = self.model(tokens, repr_layers=[layer], return_contacts=False)
                token_reps = out["representations"][layer]
                for b_idx, s in enumerate(batch):
                    L = len(s)
                    if L == 0:
                        reps.append(np.zeros(self.dim, dtype=np.float32))
                        continue
                    emb = token_reps[b_idx, 1:1 + L].mean(dim=0).detach().cpu().numpy().astype(np.float32)
                    reps.append(emb)
        return np.stack(reps, axis=0) if reps else np.zeros((0, self.dim), dtype=np.float32)

def compute_all_features(seq: str, esm_embedder: ESMEmbedder = None) -> Dict[str, float]:
    feats = {}
    feats.update(aac(seq))
    feats.update(dpc(seq))
    feats.update(gravy(seq))
    feats.update(net_charge(seq))
    feats.update(isoelectric_point(seq))
    feats.update(instability_index(seq))
    feats.update(terminal_aac(seq))
    feats.update(k_saap(seq, ks=(1, 2)))
    if esm_embedder is not None:
        emb = esm_embedder.embed_batch([seq])
        if emb.shape[0] == 1:
            for i in range(emb.shape[1]):
                feats[f"ESM2_650M_{i:04d}"] = float(emb[0, i])
    return feats

def safe_to_excel(df: pd.DataFrame, out_path: str) -> None:
    tmp_path = out_path + ".part.xlsx"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_excel(tmp_path, index=False, engine="openpyxl")
    os.replace(tmp_path, out_path)

# ==============================================================================
# Feature Templates
# ==============================================================================
TEMPLATE_FEATURES = [
    'AAC_M', 'DPC_AK', 'DPC_AL', 'DPC_AN', 'DPC_AP', 'DPC_AS', 'DPC_CA', 'DPC_CC', 'DPC_CE', 'DPC_CG', 'DPC_CH', 'DPC_CI', 'DPC_CM', 'DPC_CQ', 'DPC_CR', 'DPC_DD', 
    'DPC_DM', 'DPC_DR', 'DPC_DW', 'DPC_EC', 'DPC_EH', 'DPC_EI', 'DPC_EL', 'DPC_EN', 'DPC_ER', 'DPC_EV', 'DPC_EW', 'DPC_FC', 'DPC_FD', 'DPC_FF', 'DPC_FH', 'DPC_FT', 
    'DPC_FV', 'DPC_FW', 'DPC_GA', 'DPC_GD', 'DPC_GK', 'DPC_GL', 'DPC_HE', 'DPC_HG', 'DPC_HH', 'DPC_HI', 'DPC_IC', 'DPC_IF', 'DPC_IK', 'DPC_IP', 'DPC_IR', 'DPC_IS', 
    'DPC_IV', 'DPC_IY', 'DPC_KA', 'DPC_KC', 'DPC_KD', 'DPC_KH', 'DPC_KQ', 'DPC_KY', 'DPC_LC', 'DPC_LD', 'DPC_LE', 'DPC_LI', 'DPC_LK', 'DPC_LR', 'DPC_LT', 'DPC_LV', 
    'DPC_MA', 'DPC_MC', 'DPC_MI', 'DPC_MP', 'DPC_MT', 'DPC_NC', 'DPC_NI', 'DPC_NK', 'DPC_NM', 'DPC_NQ', 'DPC_NS', 'DPC_PQ', 'DPC_QC', 'DPC_QD', 'DPC_QF', 'DPC_QI', 
    'DPC_QS', 'DPC_RE', 'DPC_RG', 'DPC_RR', 'DPC_RS', 'DPC_RV', 'DPC_SA', 'DPC_SC', 'DPC_SG', 'DPC_SK', 'DPC_SS', 'DPC_SV', 'DPC_TC', 'DPC_TG', 'DPC_TH', 'DPC_TI', 
    'DPC_TK', 'DPC_TL', 'DPC_TQ', 'DPC_TS', 'DPC_TV', 'DPC_TY', 'DPC_VC', 'DPC_VK', 'DPC_VM', 'DPC_VQ', 'DPC_VV', 'DPC_WH', 'DPC_WQ', 'DPC_WT', 'DPC_YE', 'DPC_YG', 
    'DPC_YN', 'DPC_YT', 'N5AAC_D', 'C5AAC_G', 'C5AAC_K', 'C5AAC_M', 'N5AAC_P', 'C5AAC_Y', 'SAAP_k1_AC', 'SAAP_k1_AF', 'SAAP_k1_AH', 'SAAP_k1_AK', 'SAAP_k1_AP', 'SAAP_k1_AV', 
    'SAAP_k1_CC', 'SAAP_k1_CD', 'SAAP_k1_CE', 'SAAP_k1_CG', 'SAAP_k1_CH', 'SAAP_k1_CP', 'SAAP_k1_CQ', 'SAAP_k1_CR', 'SAAP_k1_CS', 'SAAP_k1_CT', 'SAAP_k1_DC', 'SAAP_k1_DI', 
    'SAAP_k1_DP', 'SAAP_k1_DQ', 'SAAP_k1_EA', 'SAAP_k1_EI', 'SAAP_k1_EM', 'SAAP_k1_ER', 'SAAP_k1_ET', 'SAAP_k1_FA', 'SAAP_k1_FC', 'SAAP_k1_FG', 'SAAP_k1_FL', 'SAAP_k1_FQ', 
    'SAAP_k1_GA', 'SAAP_k1_GC', 'SAAP_k1_GK', 'SAAP_k1_GL', 'SAAP_k1_GN', 'SAAP_k1_GP', 'SAAP_k1_GT', 'SAAP_k1_HT', 'SAAP_k1_IH', 'SAAP_k1_IN', 'SAAP_k1_IP', 'SAAP_k1_IT', 
    'SAAP_k1_IV', 'SAAP_k1_KA', 'SAAP_k1_KE', 'SAAP_k1_KG', 'SAAP_k1_KL', 'SAAP_k1_KN', 'SAAP_k1_KP', 'SAAP_k1_KV', 'SAAP_k1_LF', 'SAAP_k1_LQ', 'SAAP_k1_LR', 'SAAP_k1_LV', 
    'SAAP_k1_ME', 'SAAP_k1_ML', 'SAAP_k1_MN', 'SAAP_k1_NC', 'SAAP_k1_NF', 'SAAP_k1_NL', 'SAAP_k1_NQ', 'SAAP_k1_PY', 'SAAP_k1_QC', 'SAAP_k1_QD', 'SAAP_k1_QE', 'SAAP_k1_QG', 
    'SAAP_k1_RL', 'SAAP_k1_RT', 'SAAP_k1_SA', 'SAAP_k1_SW', 'SAAP_k1_SY', 'SAAP_k1_TC', 'SAAP_k1_TF', 'SAAP_k1_TH', 'SAAP_k1_TL', 'SAAP_k1_TY', 'SAAP_k1_VC', 'SAAP_k1_VI', 
    'SAAP_k1_VM', 'SAAP_k1_VT', 'SAAP_k1_WD', 'SAAP_k1_WE', 'SAAP_k1_WK', 'SAAP_k1_WL', 'SAAP_k1_WN', 'SAAP_k1_YC', 'SAAP_k1_YE', 'SAAP_k1_YL', 'SAAP_k1_YN', 'SAAP_k1_YR', 
    'SAAP_k1_YT', 'SAAP_k1_YV', 'SAAP_k1_YY', 'SAAP_k2_AE', 'SAAP_k2_AI', 'SAAP_k2_AR', 'SAAP_k2_AS', 'SAAP_k2_CC', 'SAAP_k2_CF', 'SAAP_k2_CL', 'SAAP_k2_CM', 'SAAP_k2_CP', 
    'SAAP_k2_CT', 'SAAP_k2_DA', 'SAAP_k2_DN', 'SAAP_k2_DY', 'SAAP_k2_EC', 'SAAP_k2_EI', 'SAAP_k2_ER', 'SAAP_k2_ES', 'SAAP_k2_EW', 'SAAP_k2_FD', 'SAAP_k2_FG', 'SAAP_k2_FM', 
    'SAAP_k2_FN', 'SAAP_k2_FQ', 'SAAP_k2_GC', 'SAAP_k2_GE', 'SAAP_k2_GG', 'SAAP_k2_GL', 'SAAP_k2_GN', 'SAAP_k2_GS', 'SAAP_k2_GY', 'SAAP_k2_HA', 'SAAP_k2_HN', 'SAAP_k2_HQ', 
    'SAAP_k2_HT', 'SAAP_k2_IC', 'SAAP_k2_IH', 'SAAP_k2_II', 'SAAP_k2_IN', 'SAAP_k2_IT', 'SAAP_k2_KA', 'SAAP_k2_KE', 'SAAP_k2_KG', 'SAAP_k2_KL', 'SAAP_k2_KQ', 'SAAP_k2_KV', 
    'SAAP_k2_LA', 'SAAP_k2_LG', 'SAAP_k2_LW', 'SAAP_k2_MC', 'SAAP_k2_ME', 'SAAP_k2_MK', 'SAAP_k2_MP', 'SAAP_k2_MT', 'SAAP_k2_MW', 'SAAP_k2_NE', 'SAAP_k2_NN', 'SAAP_k2_NQ', 
    'SAAP_k2_NR', 'SAAP_k2_PC', 'SAAP_k2_PE', 'SAAP_k2_PN', 'SAAP_k2_PS', 'SAAP_k2_PT', 'SAAP_k2_QE', 'SAAP_k2_QG', 'SAAP_k2_QN', 'SAAP_k2_QS', 'SAAP_k2_QT', 'SAAP_k2_QV', 
    'SAAP_k2_RM', 'SAAP_k2_RQ', 'SAAP_k2_RR', 'SAAP_k2_SP', 'SAAP_k2_ST', 'SAAP_k2_SV', 'SAAP_k2_SW', 'SAAP_k2_SY', 'SAAP_k2_TE', 'SAAP_k2_TK', 'SAAP_k2_TL', 'SAAP_k2_TQ', 
    'SAAP_k2_TW', 'SAAP_k2_TY', 'SAAP_k2_VH', 'SAAP_k2_VP', 'SAAP_k2_VY', 'SAAP_k2_WC', 'SAAP_k2_WK', 'SAAP_k2_WT', 'SAAP_k2_WV', 'SAAP_k2_YN', 'ESM2_650M_0023', 
    'ESM2_650M_0034', 'ESM2_650M_0035', 'ESM2_650M_0044', 'ESM2_650M_0053', 'ESM2_650M_0055', 'ESM2_650M_0064', 'ESM2_650M_0068', 'ESM2_650M_0072', 'ESM2_650M_0085', 
    'ESM2_650M_0115', 'ESM2_650M_0124', 'ESM2_650M_0127', 'ESM2_650M_0143', 'ESM2_650M_0146', 'ESM2_650M_0157', 'ESM2_650M_0158', 'ESM2_650M_0165', 'ESM2_650M_0169', 
    'ESM2_650M_0170', 'ESM2_650M_0177', 'ESM2_650M_0194', 'ESM2_650M_0240', 'ESM2_650M_0243', 'ESM2_650M_0247', 'ESM2_650M_0253', 'ESM2_650M_0255', 'ESM2_650M_0258', 
    'ESM2_650M_0269', 'ESM2_650M_0271', 'ESM2_650M_0277', 'ESM2_650M_0309', 'ESM2_650M_0312', 'ESM2_650M_0335', 'ESM2_650M_0343', 'ESM2_650M_0344', 'ESM2_650M_0364', 
    'ESM2_650M_0366', 'ESM2_650M_0369', 'ESM2_650M_0382', 'ESM2_650M_0391', 'ESM2_650M_0394', 'ESM2_650M_0402', 'ESM2_650M_0420', 'ESM2_650M_0429', 'ESM2_650M_0447', 
    'ESM2_650M_0465', 'ESM2_650M_0467', 'ESM2_650M_0490', 'ESM2_650M_0502', 'ESM2_650M_0527', 'ESM2_650M_0534', 'ESM2_650M_0542', 'ESM2_650M_0544', 'ESM2_650M_0572', 
    'ESM2_650M_0587', 'ESM2_650M_0592', 'ESM2_650M_0606', 'ESM2_650M_0614', 'ESM2_650M_0617', 'ESM2_650M_0620', 'ESM2_650M_0642', 'ESM2_650M_0650', 'ESM2_650M_0661', 
    'ESM2_650M_0688', 'ESM2_650M_0697', 'ESM2_650M_0724', 'ESM2_650M_0729', 'ESM2_650M_0738', 'ESM2_650M_0754', 'ESM2_650M_0763', 'ESM2_650M_0766', 'ESM2_650M_0774', 
    'ESM2_650M_0785', 'ESM2_650M_0789', 'ESM2_650M_0794', 'ESM2_650M_0810', 'ESM2_650M_0820', 'ESM2_650M_0835', 'ESM2_650M_0839', 'ESM2_650M_0843', 'ESM2_650M_0856', 
    'ESM2_650M_0862', 'ESM2_650M_0865', 'ESM2_650M_0877', 'ESM2_650M_0881', 'ESM2_650M_0889', 'ESM2_650M_0890', 'ESM2_650M_0927', 'ESM2_650M_0936', 'ESM2_650M_0937', 
    'ESM2_650M_0948', 'ESM2_650M_0954', 'ESM2_650M_0962', 'ESM2_650M_0972', 'ESM2_650M_0981', 'ESM2_650M_0983', 'ESM2_650M_1009', 'ESM2_650M_1022', 'ESM2_650M_1043', 
    'ESM2_650M_1044', 'ESM2_650M_1079', 'ESM2_650M_1081', 'ESM2_650M_1083', 'ESM2_650M_1087', 'ESM2_650M_1110', 'ESM2_650M_1126', 'ESM2_650M_1151', 'ESM2_650M_1156', 
    'ESM2_650M_1157', 'ESM2_650M_1208', 'ESM2_650M_1240', 'ESM2_650M_1259', 'ESM2_650M_1260', 'ESM2_650M_1276'
]

def main():
    warnings.filterwarnings("ignore")
    
    input_path = INPUT_DATA_PATH
    out_path = OUTPUT_DATA_PATH
    
    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    template_features = TEMPLATE_FEATURES

    try:
        df = pd.read_excel(input_path, engine="openpyxl")
    except Exception:
        df = pd.read_excel(input_path)

    cols = {c.lower(): c for c in df.columns}
    seq_col = cols.get("sequence", None)
    label_col = cols.get("label", None)
    
    if seq_col is None:
        for c in df.columns:
            if str(c).strip().lower() in ("seq", "peptide", "sequence"):
                seq_col = c
                break
    if label_col is None:
        for c in df.columns:
            if str(c).strip().lower() in ("label", "y", "target"):
                label_col = c
                break
    
    if seq_col is None or label_col is None:
        raise ValueError("Input Excel must contain 'sequence' and 'label' columns")

    sequences = df[seq_col].astype(str).tolist()
    labels = df[label_col].tolist()

    esm_embedder = None
    esm_needed = any("ESM" in f for f in template_features)

    if esm_needed:
        print("ESM features needed, initializing model...")
        try:
            esm_embedder = ESMEmbedder("esm2_t33_650M_UR50D")
            _ = esm_embedder.embed_batch(["ACDE"], batch_size=1)
        except Exception:
            print("[Warning] Cannot load ESM model")
            esm_embedder = None

    total = len(sequences)
    print(f"Start computing features... Total {total} sequences")
    
    all_rows = []
    for idx, seq in enumerate(sequences):
        feats = compute_all_features(seq, esm_embedder=esm_embedder)
        all_rows.append(feats)
        if (idx + 1) % 10 == 0:
            print(f"Progress: {idx + 1}/{total}", end="\r")
            
    print(f"\nComputation complete, filtering and aligning...")
    
    temp_df = pd.DataFrame(all_rows)
    
    final_feature_data = {}
    
    for feat_name in template_features:
        if feat_name in temp_df.columns:
            final_feature_data[feat_name] = temp_df[feat_name]
        else:
            final_feature_data[feat_name] = [0.0] * total
            
    final_feat_df = pd.DataFrame(final_feature_data)
    
    final_feat_df = final_feat_df[template_features]
    
    out_df = pd.concat([
        pd.Series(sequences, name="sequence"),
        final_feat_df,
        pd.Series(labels, name="label"),
    ], axis=1)

    safe_to_excel(out_df, out_path)
    print(f"Processing complete, results saved to: {out_path}")

if __name__ == "__main__":
    main()
