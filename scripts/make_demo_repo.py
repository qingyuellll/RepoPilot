"""生成一个"有 bug + 有失败测试 + 有跨文件调用 + 有干扰模块"的最小仓库。

为什么要有干扰模块：只有 5 个文件时 Top-5 命中率恒为 1，指标失去区分度，
消融实验看不出任何差异。这里造 15 个左右的 py 文件，让"定位"变成真问题。
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

CALC = '''"""折扣计算。"""

RATE_SCALE = 100.0


def apply_discount(price: float, rate: float) -> float:
    """按百分比打折。rate=20 表示减价 20%。"""
    return price - price * rate


def apply_coupon(price: float, amount: float) -> float:
    return max(0.0, price - amount)


def round_money(value: float) -> float:
    return round(value + 1e-9, 2)
'''

SERVICE = '''"""结算服务：把会员折扣和优惠券串起来。"""

from .calc import apply_coupon, apply_discount, round_money


def member_rate(member_level: str) -> float:
    return {"vip": 20.0, "svip": 30.0}.get(member_level, 5.0)


def checkout(cart_total: float, member_level: str, coupon: float = 0.0) -> float:
    rate = member_rate(member_level)
    discounted = apply_discount(cart_total, rate)
    return round_money(apply_coupon(discounted, coupon))
'''

MODELS = '''"""领域模型。"""

from dataclasses import dataclass, field


@dataclass
class Cart:
    items: list = field(default_factory=list)
    member_level: str = "normal"

    def total(self) -> float:
        return sum(item.get("price", 0.0) * item.get("qty", 1) for item in self.items)


@dataclass
class Coupon:
    code: str
    amount: float
    min_total: float = 0.0

    def usable(self, total: float) -> bool:
        return total >= self.min_total
'''

REPO = '''"""内存仓储：订单与购物车。"""

from .models import Cart, Coupon


class CartRepository:
    def __init__(self) -> None:
        self._carts: dict = {}
        self._coupons: dict = {}

    def save(self, cart_id: str, cart: Cart) -> None:
        self._carts[cart_id] = cart

    def load(self, cart_id: str) -> Cart:
        return self._carts.get(cart_id, Cart())

    def add_coupon(self, coupon: Coupon) -> None:
        self._coupons[coupon.code] = coupon

    def find_coupon(self, code: str) -> Coupon | None:
        return self._coupons.get(code)
'''

PROMO = '''"""促销规则。"""

from .calc import apply_discount
from .models import Coupon


def seasonal_rate(month: int) -> float:
    return 15.0 if month in (11, 12) else 0.0


def stack_rate(base: float, extra: float) -> float:
    return min(90.0, base + extra)


def coupon_amount(coupon: Coupon, total: float) -> float:
    return coupon.amount if coupon.usable(total) else 0.0


def legacy_discount(price: float, rate: float) -> float:
    """历史实现，仅供对照，不要在新代码里调用。"""
    return apply_discount(price, rate)
'''

API = '''"""对外接口层。"""

from .repo import CartRepository
from .service import checkout


def handle_checkout(cart_id: str, repo: CartRepository, coupon: float = 0.0) -> dict:
    cart = repo.load(cart_id)
    total = cart.total()
    final = checkout(total, cart.member_level, coupon)
    return {"cart_id": cart_id, "total": total, "final": final, "ok": final >= 0}


def handle_add_coupon(code: str, amount: float, repo: CartRepository) -> dict:
    from .models import Coupon

    repo.add_coupon(Coupon(code=code, amount=amount))
    return {"ok": True, "code": code}
'''

UTILS = '''"""通用工具。"""

import time


def now_ts() -> float:
    return time.time()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


def chunk_list(items: list, size: int) -> list:
    return [items[i:i + size] for i in range(0, len(items), size)]
'''

LEGACY = '''"""遗留定价逻辑（v1），已被 pkg.calc 取代，保留用于对照。"""


def apply_discount(price: float, rate: float) -> float:
    return price - rate


def apply_tax(price: float, tax: float = 0.06) -> float:
    return price * (1 + tax)
'''

TEST_CALC = '''from pkg.calc import apply_discount, round_money


def test_discount_100_at_20():
    assert apply_discount(100, 20) == 80.0


def test_discount_200_at_10():
    assert apply_discount(200, 10) == 180.0


def test_round_money():
    assert round_money(1.005) == 1.01
'''

TEST_SERVICE = '''from pkg.service import checkout, member_rate


def test_vip_checkout():
    assert checkout(100, "vip") == 80.0


def test_default_rate():
    assert member_rate("normal") == 5.0
'''

TEST_REPO = '''from pkg.models import Cart, Coupon
from pkg.repo import CartRepository


def test_cart_total():
    cart = Cart(items=[{"price": 50, "qty": 2}, {"price": 25, "qty": 1}])
    assert cart.total() == 125


def test_coupon_usable():
    assert Coupon("A", 10, 50).usable(60)
'''

FILLER = '''"""{doc}"""

from .utils import clamp, safe_div


def {f1}(value: float) -> float:
    return clamp(value, 0.0, 100.0)


def {f2}(a: float, b: float) -> float:
    return safe_div(a, b)


def {f3}(values: list) -> float:
    return sum(values) / len(values) if values else 0.0
'''

FILLER_DOCS = [
    ("m01", "价格区间处理", "floor_price", "price_ratio", "avg_price"),
    ("m02", "库存校验", "clamp_stock", "stock_ratio", "avg_stock"),
    ("m03", "运费估算", "floor_shipping", "shipping_ratio", "avg_shipping"),
    ("m04", "发票计算", "clamp_invoice", "invoice_ratio", "avg_invoice"),
    ("m05", "积分换算", "clamp_points", "points_ratio", "avg_points"),
    ("m06", "日志采样", "clamp_sample", "sample_ratio", "avg_sample"),
]

ISSUES = [
    {
        "id": "demo-1",
        "issue": "运行 pytest 时 `test_discount_100_at_20` 失败：apply_discount(100, 20) 返回 1980.0，"
                 "但期望 80.0。折扣率似乎被当成了绝对值在减。",
        "test_cmd": "tests/test_calc.py",
        "gold_files": ["pkg/calc.py"],
    },
    {
        "id": "demo-2",
        "issue": "会员结算金额不合理：checkout(100, 'vip') 返回负数，用户下单后余额反而增加。",
        "test_cmd": "tests/",
        "gold_files": ["pkg/calc.py", "pkg/service.py"],
    },
    {
        "id": "demo-3",
        "issue": "`apply_discount` 的注释说 rate=20 表示减价 20%，但实现里没有除以 RATE_SCALE (100)。",
        "test_cmd": "tests/test_calc.py",
        "gold_files": ["pkg/calc.py"],
    },
]


def _looks_like_demo(root: Path) -> bool:
    readme = root / "README.md"
    try:
        return readme.is_file() and "RepoPilot 演示" in readme.read_text(encoding="utf-8")
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/demo_repo")
    ap.add_argument("--force", action="store_true", help="覆盖非示例目录")
    a = ap.parse_args(argv)

    root = Path(a.out).resolve()
    if root.exists() and any(root.iterdir()) and not _looks_like_demo(root) and not a.force:
        print(f"[demo] 目标目录非空且不是示例仓库：{root}")
        print("[demo] 确认要覆盖请加 --force")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    for d in ("pkg", "pkg/legacy", "tests"):
        (root / d).mkdir(parents=True, exist_ok=True)

    files = {
        "pkg/__init__.py": "",
        "pkg/legacy/__init__.py": "",
        "pkg/calc.py": CALC,
        "pkg/service.py": SERVICE,
        "pkg/models.py": MODELS,
        "pkg/repo.py": REPO,
        "pkg/promotions.py": PROMO,
        "pkg/api.py": API,
        "pkg/utils.py": UTILS,
        "pkg/legacy/pricing_v1.py": LEGACY,
        "tests/test_calc.py": TEST_CALC,
        "tests/test_service.py": TEST_SERVICE,
        "tests/test_repo.py": TEST_REPO,
    }
    for i, (mod, doc, f1, f2, f3) in enumerate(FILLER_DOCS):
        files[f"pkg/{mod}.py"] = FILLER.format(doc=doc, f1=f1, f2=f2, f3=f3)

    for rel, content in files.items():
        (root / rel).write_text(content, encoding="utf-8")
    (root / "README.md").write_text("# demo shop pricing\n\n用于 RepoPilot 演示的最小仓库。\n",
                                    encoding="utf-8")
    (root / "eval_issues.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in ISSUES) + "\n", encoding="utf-8")

    if not (root / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=root, check=False, timeout=30)
    subprocess.run(["git", "config", "user.email", "demo@repopilot.local"],
                   cwd=root, check=False, timeout=30)
    subprocess.run(["git", "config", "user.name", "RepoPilot Demo"],
                   cwd=root, check=False, timeout=30)
    subprocess.run(["git", "add", "-A"], cwd=root, check=False, timeout=30)
    subprocess.run(["git", "commit", "-qm", "demo: pricing bug"],
                   cwd=root, check=False, timeout=60)

    print(f"[demo] 已生成: {root}  （{len(files)} 个 py 文件）")
    print(f"[demo] 评测集: {root / 'eval_issues.jsonl'}（{len(ISSUES)} 条）")
    print(f'[demo] 下一步: python -m repopilot.cli --repo "{root}" index --full')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
