import json
import re
from dataclasses import dataclass
from pathlib import Path


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
SMILES_TOKEN_PATTERN = re.compile(
    r"(\[[^\[\]]+\]|Br|Cl|Si|Se|Na|Ca|Li|Al|Mg|Zn|Fe|Cu|Mn|Hg|Sn|Ag|Au|"
    r"%\d{2}|\d|\.|\(|\)|=|#|-|\+|\\|/|:|~|@|\?|>|"
    r"\*|\$|[A-Za-z])"
)


@dataclass
class SmilesTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int

    @classmethod
    def build(cls, smiles_list: list[str]) -> "SmilesTokenizer":
        vocab_tokens = sorted({token for s in smiles_list for token in cls.tokenize(s)})
        tokens = SPECIAL_TOKENS + vocab_tokens
        stoi = {tok: idx for idx, tok in enumerate(tokens)}
        itos = {idx: tok for tok, idx in stoi.items()}
        return cls(
            stoi=stoi,
            itos=itos,
            pad_id=stoi["<pad>"],
            bos_id=stoi["<bos>"],
            eos_id=stoi["<eos>"],
            unk_id=stoi["<unk>"],
        )

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @staticmethod
    def tokenize(smile: str) -> list[str]:
        tokens = SMILES_TOKEN_PATTERN.findall(smile)
        if "".join(tokens) != smile:
            return list(smile)
        return tokens

    def token_length(self, smile: str) -> int:
        return len(self.tokenize(smile)) + 2

    def fits_max_len(self, smile: str, max_len: int) -> bool:
        return self.token_length(smile) <= max_len

    def encode(self, smile: str, max_len: int) -> list[int]:
        tokens = self.tokenize(smile)
        ids = [self.bos_id] + [self.stoi.get(tok, self.unk_id) for tok in tokens] + [self.eos_id]
        if len(ids) > max_len:
            raise ValueError(
                f"SMILES token length {len(ids)} exceeds configured max_len={max_len}: {smile}"
            )
        ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids

    def decode(self, token_ids: list[int]) -> str:
        tokens: list[str] = []
        for tid in token_ids:
            if tid == self.eos_id:
                break
            if tid in (self.pad_id, self.bos_id):
                continue
            tok = self.itos.get(tid, "")
            if tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)
        return "".join(tokens)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"stoi": self.stoi}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SmilesTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        stoi = {k: int(v) for k, v in payload["stoi"].items()}
        itos = {idx: tok for tok, idx in stoi.items()}
        return cls(
            stoi=stoi,
            itos=itos,
            pad_id=stoi["<pad>"],
            bos_id=stoi["<bos>"],
            eos_id=stoi["<eos>"],
            unk_id=stoi["<unk>"],
        )
