import torch

def make_default_phenotype(
        dtype: torch.dtype, device: torch.device, phenotype_labels: list[str], batch_size: int = 1
):
    phenotype_kwargs = {
        key : torch.full((batch_size,), fill_value=0.5, dtype=dtype, device=device)
        for key in phenotype_labels
    }
    # phenotype_kwargs['age'] = torch.linspace(0.0, 1.0, batch_size, dtype=dtype, device=device)
    # print(phenotype_kwargs)
    return phenotype_kwargs

from typing import Literal
from dataclasses import dataclass

Sex = Literal["male", "female", "other"]

def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def normalize(value: float, mean: float, std: float) -> float:
    return clamp((value - mean) / std)

@dataclass
class BodyMeasurement:
    # ───────── 基本情報 ─────────
    sex: Sex
    age: int                     # years
    height_cm: float             # cm
    weight_kg: float             # kg

    # ───────── 四肢長 ─────────
    inseam_cm: float             # 股下
    arm_length_cm: float         # 肩〜手首

    # ───────── 主要周径（トップ前提） ─────────
    top_bust_circ_cm: float      # トップバスト
    under_bust_circ_cm: float    # アンダーバスト
    waist_circ_cm: float         # ウエスト
    hip_circ_cm: float           # ヒップ

    # ───────── 末端周径 ─────────
    upper_arm_circ_cm: float     # 上腕周径
    thigh_circ_cm: float         # 太もも周径
    calf_circ_cm: float          # ふくらはぎ周径

    # ───────── 主観評価 ─────────
    muscle_level: Literal["low", "normal", "high"]      # 筋肉量の自己評価
    body_fat_level: Literal["lean", "average", "soft"]  # 体脂肪感

    def bmi(self) -> float:
        """Body Mass Index"""
        height_m = self.height_cm / 100.0
        return self.weight_kg / (height_m ** 2)

    def bust_difference(self) -> float:
        """Top bust - under bust (cm), used for cupsize estimation"""
        return self.top_bust_circ_cm - self.under_bust_circ_cm

    def inseam_ratio(self) -> float:
        """Inseam / height ratio, used for proportions"""
        return self.inseam_cm / self.height_cm

    def make_phenotype(
            self, dtype: torch.dtype, device: torch.device, phenotype_labels: list[str], batch_size: int = 1
    ):
        """
        Create batched torch.Tensor phenotype dict from estimated phenotype.
        """
        estimated = self.estimate_phenotype()
        # phenotype_kwargs: dict[str, torch.Tensor] = {}
        phenotype_kwargs = {
            key : torch.full((batch_size,), fill_value=0.5, dtype=dtype, device=device)
            for key in phenotype_labels
        }
        for key in phenotype_labels:
            value = estimated.get(key)
            if value is None:
                continue

            phenotype_kwargs[key] = torch.full(
                (batch_size,),
                fill_value=float(value),
                dtype=dtype,
                device=device,
            )

        # phenotype_kwargs['gender'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['age'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['weight'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['height'] = torch.full((batch_size,), 999)

        # phenotype_kwargs['muscle'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['proportions'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['cupsize'] = torch.full((batch_size,), 999)
        # phenotype_kwargs['firmness'] = torch.full((batch_size,), 999)

        # phenotype_kwargs['african'] = torch.full((batch_size,), 0.0)
        # phenotype_kwargs['asian'] = torch.full((batch_size,), 1.0)
        # phenotype_kwargs['caucasian'] = torch.full((batch_size,), 0.0)

        return phenotype_kwargs

    def estimate_phenotype_test(
            self, dtype: torch.dtype, device: torch.device, phenotype_labels: list[str], batch_size: int = 1
    ):
        phenotype: dict[str, float] = {
            "gender": 0.0,
            "age": 0.5,
            "height": 0.0,
            "weight": 0.5,
            "muscle": 0.5,
            "proportions": 0.5,
            "cupsize": 0.0,
            "firmness": 0.5,
            "african": 0.0,
            "asian": 1.0,
            "caucasian": 0.0,
        }
        phenotype_kwargs: dict[str, torch.Tensor] = {}
        for key, value in phenotype.items():
            phenotype_kwargs[key] = torch.full(
                (batch_size,),
                fill_value=float(value),
                dtype=dtype,
                device=device,
            )
        return phenotype_kwargs

    def estimate_phenotype(self) -> dict[str, float]:
        phenotype: dict[str, float] = {}

        # gender
        if self.sex == "male":
            phenotype["gender"] = 1.0
        elif self.sex == "female":
            phenotype["gender"] = -1.0
        else:
            phenotype["gender"] = 0.0

        # age
        # phenotype["age"] = normalize(self.age, mean=35.0, std=20.0)

        # height
        # phenotype["height"] = normalize(self.height_cm, mean=170.0, std=15.0)

        # weight (via BMI)
        # phenotype["weight"] = normalize(self.bmi(), mean=22.0, std=4.0)

        # muscle
        # muscle_base = {
        #     "low": -0.7,
        #     "normal": 0.0,
        #     "high": 0.7,
        # }[self.muscle_level]

        # limb_bulk = (self.upper_arm_circ_cm + self.thigh_circ_cm) / 2.0
        # muscle_corr = normalize(limb_bulk, mean=55.0, std=8.0)

        # phenotype["muscle"] = clamp(0.7 * muscle_base + 0.3 * muscle_corr)

        # proportions
        # phenotype["proportions"] = normalize(
        #     self.inseam_ratio(), mean=0.45, std=0.05
        # )

        # cupsize
        # phenotype["cupsize"] = normalize(
        #     self.bust_difference(), mean=12.0, std=6.0
        # )

        # firmness
        # firmness = -0.5 * normalize(self.age, mean=35.0, std=20.0)

        # if self.body_fat_level == "lean":
        #     firmness += 0.3
        # elif self.body_fat_level == "soft":
        #     firmness -= 0.3

        # phenotype["firmness"] = clamp(firmness)

        # ethnicity (neutral)
        phenotype["african"] = -1.0
        phenotype["asian"] = 1.0
        phenotype["caucasian"] = -1.0

        return phenotype

def make_asian_man_body_measurement():
    return BodyMeasurement(
        sex="male",
        age=25,
        height_cm=172.0,
        weight_kg=68.0,

        inseam_cm=78.0,          # 脚長比率 ≈ 0.45
        arm_length_cm=60.0,      # 肩〜手首

        top_bust_circ_cm=92.0,   # 胸囲
        under_bust_circ_cm=86.0, # 胸郭
        waist_circ_cm=78.0,      # ウエスト
        hip_circ_cm=94.0,        # ヒップ

        upper_arm_circ_cm=30.0,  # 上腕（力を抜いた状態）
        thigh_circ_cm=54.0,      # 太もも
        calf_circ_cm=36.0,       # ふくらはぎ

        muscle_level="normal",
        body_fat_level="average",
    )
