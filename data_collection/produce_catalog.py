"""
FRUITVISION AI - Scalable Global Produce Catalog & Taxonomy Registry
Defines fruit and vegetable categories, aliases, biological ripeness stages,
and post-harvest storage parameters. Supports dynamic category extension via
JSON configuration without modifying core application code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional


CUSTOM_CATALOG_PATH = (
    Path(__file__).resolve().parent.parent / "datasets" / "metadata" / "custom_categories.json"
)


@dataclass
class ProduceSpec:
    canonical_name: str
    display_name: str
    category: str  # "fruit" | "vegetable"
    ripeness_applicable: bool
    ripeness_stages: List[str] = field(default_factory=list)
    ripeness_stage_map: Dict[str, str] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)
    optimal_temp_c: tuple[float, float] = (4.0, 12.0)
    optimal_humidity_pct: tuple[float, float] = (85.0, 95.0)
    ethylene_sensitive: bool = False
    typical_shelf_life_days: int = 7
    supported_in_yolo: bool = False
    supported_in_ripeness: bool = False
    supported_in_freshness: bool = False


def _fruit(
    name: str,
    display: str,
    ripeness_applicable: bool = True,
    stages: Optional[List[str]] = None,
    stage_map: Optional[Dict[str, str]] = None,
    aliases: Optional[List[str]] = None,
    temp: tuple[float, float] = (2.0, 10.0),
    hum: tuple[float, float] = (85.0, 95.0),
    ethylene: bool = True,
    shelf_days: int = 7,
) -> ProduceSpec:
    default_stages = stages or ["Unripe", "Semi-Ripe", "Ripe", "Overripe"]
    default_map = stage_map or {
        "unripe": default_stages[0],
        "semi_ripe": default_stages[min(1, len(default_stages) - 1)],
        "ripe": default_stages[min(2, len(default_stages) - 1)],
        "overripe": default_stages[-1],
    }
    return ProduceSpec(
        canonical_name=name,
        display_name=display,
        category="fruit",
        ripeness_applicable=ripeness_applicable,
        ripeness_stages=default_stages if ripeness_applicable else [],
        ripeness_stage_map=default_map if ripeness_applicable else {},
        aliases=aliases or [],
        optimal_temp_c=temp,
        optimal_humidity_pct=hum,
        ethylene_sensitive=ethylene,
        typical_shelf_life_days=shelf_days,
    )


def _veg(
    name: str,
    display: str,
    ripeness_applicable: bool = False,
    stages: Optional[List[str]] = None,
    stage_map: Optional[Dict[str, str]] = None,
    aliases: Optional[List[str]] = None,
    temp: tuple[float, float] = (2.0, 10.0),
    hum: tuple[float, float] = (90.0, 95.0),
    ethylene: bool = False,
    shelf_days: int = 7,
) -> ProduceSpec:
    default_stages = stages or (["Green", "Breaker", "Turning", "Red-Ripe"] if ripeness_applicable else [])
    default_map = stage_map or (
        {
            "unripe": default_stages[0],
            "semi_ripe": default_stages[min(1, len(default_stages) - 1)],
            "ripe": default_stages[min(2, len(default_stages) - 1)],
            "overripe": default_stages[-1],
        }
        if ripeness_applicable and default_stages
        else {}
    )
    return ProduceSpec(
        canonical_name=name,
        display_name=display,
        category="vegetable",
        ripeness_applicable=ripeness_applicable,
        ripeness_stages=default_stages,
        ripeness_stage_map=default_map,
        aliases=aliases or [],
        optimal_temp_c=temp,
        optimal_humidity_pct=hum,
        ethylene_sensitive=ethylene,
        typical_shelf_life_days=shelf_days,
    )


CORE_PRODUCE_SPECS: List[ProduceSpec] = [
    # --- FRUITS (28+ specified + additional common fruits) ---
    _fruit("apple", "Apple", aliases=["apples", "granny_smith", "red_delicious"], temp=(0.0, 4.0), hum=(90.0, 95.0), shelf_days=21),
    _fruit(
        "banana", "Banana",
        stages=["Green", "Turning", "Ripe", "Overripe"],
        stage_map={"unripe": "Green", "semi_ripe": "Turning", "ripe": "Ripe", "overripe": "Overripe"},
        aliases=["bananas", "plantain", "green_banana"],
        temp=(13.0, 15.0), hum=(85.0, 95.0), shelf_days=5,
    ),
    _fruit("mango", "Mango", aliases=["mangoes", "mangos"], temp=(10.0, 13.0), hum=(85.0, 90.0), shelf_days=7),
    _fruit("orange", "Orange", ripeness_applicable=False, aliases=["oranges", "mandarin", "tangerine"], temp=(3.0, 8.0), hum=(85.0, 90.0), ethylene=False, shelf_days=14),
    _fruit("papaya", "Papaya", aliases=["papayas", "pawpaw", "green_papaya"], temp=(7.0, 13.0), hum=(85.0, 90.0), shelf_days=5),
    _fruit("guava", "Guava", aliases=["guavas"], temp=(5.0, 10.0), hum=(85.0, 90.0), shelf_days=5),
    _fruit("grapes", "Grapes", ripeness_applicable=False, aliases=["grape"], temp=(-0.5, 2.0), hum=(90.0, 95.0), ethylene=False, shelf_days=10),
    _fruit("pomegranate", "Pomegranate", ripeness_applicable=False, aliases=["pomegranates"], temp=(5.0, 7.0), hum=(90.0, 95.0), ethylene=False, shelf_days=21),
    _fruit("pineapple", "Pineapple", aliases=["pineapples"], temp=(7.0, 13.0), hum=(85.0, 90.0), ethylene=False, shelf_days=7),
    _fruit("watermelon", "Watermelon", ripeness_applicable=False, aliases=["watermelons"], temp=(10.0, 15.0), hum=(85.0, 90.0), ethylene=True, shelf_days=14),
    _fruit("muskmelon", "Muskmelon", aliases=["cantaloupe", "melon", "honeydew", "rockmelon"], temp=(2.0, 5.0), hum=(90.0, 95.0), shelf_days=7),
    _fruit("lemon", "Lemon", ripeness_applicable=False, aliases=["lemons", "lime"], temp=(10.0, 13.0), hum=(85.0, 90.0), ethylene=False, shelf_days=21),
    _fruit("sweet_lime", "Sweet Lime", ripeness_applicable=False, aliases=["mosambi", "sweet_lemon"], temp=(8.0, 12.0), hum=(85.0, 90.0), ethylene=False, shelf_days=14),
    _fruit("pear", "Pear", aliases=["pears"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=10),
    _fruit("kiwi", "Kiwi", aliases=["kiwifruit", "kiwi_fruit"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=14),
    _fruit("strawberry", "Strawberry", ripeness_applicable=False, aliases=["strawberries"], temp=(0.0, 2.0), hum=(90.0, 95.0), ethylene=False, shelf_days=3),
    _fruit(
        "avocado", "Avocado",
        stages=["Unripe", "Ripe", "Overripe"],
        stage_map={"unripe": "Unripe", "semi_ripe": "Unripe", "ripe": "Ripe", "overripe": "Overripe"},
        aliases=["avocados"],
        temp=(5.0, 12.0), hum=(85.0, 90.0), shelf_days=5,
    ),
    _fruit("chikoo", "Chikoo", aliases=["sapota", "sapodilla"], temp=(12.0, 16.0), hum=(85.0, 90.0), shelf_days=5),
    _fruit("dragon_fruit", "Dragon Fruit", aliases=["pitaya", "dragonfruit"], temp=(6.0, 10.0), hum=(85.0, 90.0), ethylene=False, shelf_days=10),
    _fruit("jackfruit", "Jackfruit", aliases=["jack_fruit"], temp=(11.0, 13.0), hum=(85.0, 90.0), shelf_days=6),
    _fruit("coconut", "Coconut", ripeness_applicable=False, aliases=["coconuts"], temp=(0.0, 2.0), hum=(80.0, 85.0), ethylene=False, shelf_days=30),
    _fruit("peach", "Peach", aliases=["peaches", "nectarine"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=5),
    _fruit("plum", "Plum", aliases=["plums"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=7),
    _fruit("cherry", "Cherry", ripeness_applicable=False, aliases=["cherries"], temp=(-0.5, 1.0), hum=(90.0, 95.0), ethylene=False, shelf_days=5),
    _fruit("litchi", "Litchi", ripeness_applicable=False, aliases=["lychee", "lichee"], temp=(1.0, 5.0), hum=(90.0, 95.0), ethylene=False, shelf_days=5),
    _fruit("custard_apple", "Custard Apple", aliases=["sitaphal", "sugar_apple", "cherimoya"], temp=(13.0, 16.0), hum=(85.0, 90.0), shelf_days=4),
    _fruit("fig", "Fig", aliases=["figs"], temp=(0.0, 2.0), hum=(85.0, 90.0), shelf_days=3),
    _fruit("dates", "Dates", ripeness_applicable=False, aliases=["date_fruit", "date"], temp=(0.0, 5.0), hum=(70.0, 75.0), ethylene=False, shelf_days=45),
    # Additional fruits
    _fruit("blueberry", "Blueberry", ripeness_applicable=False, aliases=["blueberries"], temp=(0.0, 2.0), hum=(90.0, 95.0), ethylene=False, shelf_days=7),
    _fruit("raspberry", "Raspberry", ripeness_applicable=False, aliases=["raspberries"], temp=(0.0, 2.0), hum=(90.0, 95.0), ethylene=False, shelf_days=3),
    _fruit("apricot", "Apricot", aliases=["apricots"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=5),
    _fruit("grapefruit", "Grapefruit", ripeness_applicable=False, aliases=["grapefruits"], temp=(10.0, 15.0), hum=(85.0, 90.0), ethylene=False, shelf_days=21),

    # --- VEGETABLES (28+ specified + additional common vegetables) ---
    _veg(
        "tomato", "Tomato", ripeness_applicable=True,
        stages=["Green", "Breaker", "Turning", "Red-Ripe"],
        stage_map={"unripe": "Green", "semi_ripe": "Turning", "ripe": "Red-Ripe", "overripe": "Red-Ripe"},
        aliases=["tomatoes", "cherry_tomato"],
        temp=(10.0, 15.0), hum=(85.0, 95.0), ethylene=True, shelf_days=7,
    ),
    _veg("potato", "Potato", aliases=["potatoes"], temp=(7.0, 10.0), hum=(90.0, 95.0), shelf_days=30),
    _veg("onion", "Onion", aliases=["onions", "red_onion", "spring_onion"], temp=(0.0, 4.0), hum=(65.0, 70.0), shelf_days=30),
    _veg("brinjal", "Brinjal", aliases=["eggplant", "aubergine"], temp=(8.0, 12.0), hum=(90.0, 95.0), ethylene=True, shelf_days=7),
    _veg("carrot", "Carrot", aliases=["carrots"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=21),
    _veg("cucumber", "Cucumber", aliases=["cucumbers"], temp=(10.0, 13.0), hum=(90.0, 95.0), ethylene=True, shelf_days=7),
    _veg("capsicum", "Capsicum", ripeness_applicable=True, stages=["Green", "Turning", "Ripe", "Overripe"], aliases=["bell_pepper", "pepper", "sweet_pepper"], temp=(7.0, 10.0), hum=(90.0, 95.0), shelf_days=10),
    _veg("green_chilli", "Green Chilli", aliases=["chili", "chilli", "chili_pepper", "jalapeno"], temp=(7.0, 10.0), hum=(90.0, 95.0), shelf_days=10),
    _veg("cauliflower", "Cauliflower", aliases=["cauliflowers"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=10),
    _veg("cabbage", "Cabbage", aliases=["cabbages"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=21),
    _veg("broccoli", "Broccoli", aliases=["broccolis"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=5),
    _veg("beans", "Beans", aliases=["green_beans", "french_beans", "string_bean"], temp=(4.0, 7.0), hum=(90.0, 95.0), ethylene=True, shelf_days=7),
    _veg("okra", "Okra", aliases=["ladyfinger", "bhindi"], temp=(7.0, 10.0), hum=(90.0, 95.0), ethylene=True, shelf_days=4),
    _veg("bitter_gourd", "Bitter Gourd", aliases=["karela", "bitter_melon"], temp=(10.0, 12.0), hum=(85.0, 90.0), ethylene=True, shelf_days=7),
    _veg("bottle_gourd", "Bottle Gourd", aliases=["lauki", "calabash"], temp=(10.0, 12.0), hum=(90.0, 95.0), shelf_days=10),
    _veg("ridge_gourd", "Ridge Gourd", aliases=["turai", "luffa"], temp=(10.0, 12.0), hum=(90.0, 95.0), shelf_days=6),
    _veg("pumpkin", "Pumpkin", aliases=["pumpkins", "squash"], temp=(10.0, 13.0), hum=(60.0, 70.0), shelf_days=45),
    _veg("beetroot", "Beetroot", aliases=["beet", "beets"], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=21),
    _veg("radish", "Radish", aliases=["radishes", "mooli"], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=14),
    _veg("sweet_potato", "Sweet Potato", aliases=["sweet_potatoes", "yam"], temp=(13.0, 16.0), hum=(85.0, 90.0), shelf_days=30),
    _veg("spinach", "Spinach", aliases=["palak", "leafy_greens"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=4),
    _veg("coriander", "Coriander", aliases=["cilantro", "dhaniya", "coriander_leaves"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=4),
    _veg("drumstick", "Drumstick", aliases=["moringa"], temp=(8.0, 12.0), hum=(85.0, 90.0), shelf_days=7),
    _veg("mushroom", "Mushroom", aliases=["mushrooms", "button_mushroom"], temp=(0.0, 2.0), hum=(90.0, 95.0), shelf_days=4),
    _veg("peas", "Peas", aliases=["green_peas", "pea"], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=7),
    _veg("corn", "Corn", aliases=["sweet_corn", "maize"], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=5),
    _veg("garlic", "Garlic", aliases=["garlics"], temp=(0.0, 2.0), hum=(60.0, 70.0), shelf_days=60),
    _veg("ginger", "Ginger", aliases=["gingers"], temp=(12.0, 14.0), hum=(65.0, 75.0), shelf_days=30),
    # Additional vegetables
    _veg("zucchini", "Zucchini", aliases=["courgette"], temp=(5.0, 10.0), hum=(90.0, 95.0), shelf_days=7),
    _veg("lettuce", "Lettuce", aliases=["lettuces"], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=5),
    _veg("asparagus", "Asparagus", aliases=[], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=7),
    _veg("celery", "Celery", aliases=[], temp=(0.0, 2.0), hum=(95.0, 98.0), ethylene=True, shelf_days=14),
    _veg("turnip", "Turnip", aliases=["turnips"], temp=(0.0, 2.0), hum=(95.0, 98.0), shelf_days=21),
    _veg("snake_gourd", "Snake Gourd", aliases=["chichinda"], temp=(10.0, 12.0), hum=(90.0, 95.0), shelf_days=6),
]


class ProduceCatalog:
    """Scalable produce taxonomy with alias normalization and dynamic JSON extension."""

    def __init__(self, custom_path: Path = CUSTOM_CATALOG_PATH) -> None:
        self.custom_path = custom_path
        self._by_name: Dict[str, ProduceSpec] = {}
        self._alias_map: Dict[str, str] = {}
        self._load_core()
        self._load_custom()

    def _load_core(self) -> None:
        for spec in CORE_PRODUCE_SPECS:
            self._register_in_memory(spec)

    def _load_custom(self) -> None:
        if not self.custom_path.exists():
            return
        try:
            data = json.loads(self.custom_path.read_text(encoding="utf-8"))
            for item in data.get("categories", []):
                spec = ProduceSpec(
                    canonical_name=item["canonical_name"],
                    display_name=item["display_name"],
                    category=item["category"],
                    ripeness_applicable=bool(item.get("ripeness_applicable", False)),
                    ripeness_stages=list(item.get("ripeness_stages", [])),
                    ripeness_stage_map=dict(item.get("ripeness_stage_map", {})),
                    aliases=list(item.get("aliases", [])),
                    optimal_temp_c=tuple(item.get("optimal_temp_c", [4.0, 12.0])),
                    optimal_humidity_pct=tuple(item.get("optimal_humidity_pct", [85.0, 95.0])),
                    ethylene_sensitive=bool(item.get("ethylene_sensitive", False)),
                    typical_shelf_life_days=int(item.get("typical_shelf_life_days", 7)),
                    supported_in_yolo=bool(item.get("supported_in_yolo", False)),
                    supported_in_ripeness=bool(item.get("supported_in_ripeness", False)),
                    supported_in_freshness=bool(item.get("supported_in_freshness", False)),
                )
                self._register_in_memory(spec)
        except Exception:
            pass

    def _register_in_memory(self, spec: ProduceSpec) -> None:
        key = self._norm(spec.canonical_name)
        self._by_name[key] = spec
        self._alias_map[key] = key
        self._alias_map[self._norm(spec.display_name)] = key
        for alias in spec.aliases:
            self._alias_map[self._norm(alias)] = key

    @staticmethod
    def _norm(raw: str) -> str:
        return (
            raw.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
            .replace("__", "_")
        )

    def resolve(self, raw_label: str) -> Optional[ProduceSpec]:
        """Resolve any raw dataset label or alias to a canonical ProduceSpec."""
        norm = self._norm(raw_label)
        if norm in self._alias_map:
            return self._by_name[self._alias_map[norm]]
        # Strip trailing plural 's' or 'es' if exact alias missing
        if norm.endswith("es") and norm[:-2] in self._alias_map:
            return self._by_name[self._alias_map[norm[:-2]]]
        if norm.endswith("s") and norm[:-1] in self._alias_map:
            return self._by_name[self._alias_map[norm[:-1]]]
        return None

    def get_biological_ripeness_label(self, produce_name: str, universal_stage: str) -> str:
        """Translate a universal ripeness stage to a biologically accurate label."""
        spec = self.resolve(produce_name)
        if not spec:
            return universal_stage.replace("_", "-").title()
        if not spec.ripeness_applicable:
            return "Maturity/Freshness Assessed (Ripeness N/A)"
        u = self._norm(universal_stage)
        return spec.ripeness_stage_map.get(u, universal_stage.replace("_", "-").title())

    def all_specs(self) -> List[ProduceSpec]:
        return list(self._by_name.values())

    def fruits(self) -> List[ProduceSpec]:
        return [s for s in self._by_name.values() if s.category == "fruit"]

    def vegetables(self) -> List[ProduceSpec]:
        return [s for s in self._by_name.values() if s.category == "vegetable"]

    def add_category(self, spec: ProduceSpec, persist: bool = True) -> None:
        """Dynamically add a new produce category without modifying source code."""
        self._register_in_memory(spec)
        if persist:
            self.custom_path.parent.mkdir(parents=True, exist_ok=True)
            existing = {"categories": []}
            if self.custom_path.exists():
                try:
                    existing = json.loads(self.custom_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {"categories": []}
            cats = [c for c in existing.get("categories", []) if c.get("canonical_name") != spec.canonical_name]
            cats.append(asdict(spec))
            self.custom_path.write_text(json.dumps({"categories": cats}, indent=2), encoding="utf-8")


CATALOG = ProduceCatalog()


if __name__ == "__main__":
    print(f"Total registered produce categories: {len(CATALOG.all_specs())}")
    print(f"  Fruits: {len(CATALOG.fruits())}")
    print(f"  Vegetables: {len(CATALOG.vegetables())}")
    for sample in ["Banana", "Eggplant", "Bell Pepper", "Tomato", "Potato", "UnknownFruit"]:
        resolved = CATALOG.resolve(sample)
        print(f"  resolve('{sample}') -> {resolved.canonical_name if resolved else 'UNSUPPORTED'}")
