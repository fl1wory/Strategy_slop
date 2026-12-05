#!/usr/bin/env python3
"""
Data consistency and schema validator for Slop simulation data files.
Ensures referential integrity, positive numerical bounds, and schema completeness.
No external dependencies (Pure Python 3 standard library).
"""

import sys
import json
from pathlib import Path


def log_error(errors, file_name, msg):
    errors.append(f"[{file_name}] ERROR: {msg}")


def log_ok(msg):
    print(f"  [OK] {msg}")


def validate_data(data_dir: Path) -> bool:
    errors = []
    print(f"Starting data validation in: {data_dir.resolve()}\n")

    # 1. Load and parse items.json
    items_file = data_dir / "items.json"
    if not items_file.exists():
        log_error(errors, "items.json", "File not found")
        return False

    with open(items_file, "r", encoding="utf-8") as f:
        items_data = json.load(f)

    item_ids = set()
    for item in items_data.get("items", []):
        iid = item.get("id")
        if not iid or not isinstance(iid, str):
            log_error(errors, "items.json", f"Invalid item id: {iid}")
        elif iid in item_ids:
            log_error(errors, "items.json", f"Duplicate item id: {iid}")
        else:
            item_ids.add(iid)

        stack_limit = item.get("stack_limit", 0)
        if not isinstance(stack_limit, int) or stack_limit <= 0:
            log_error(errors, "items.json", f"Item '{iid}' must have positive integer stack_limit, got: {stack_limit}")

    log_ok(f"items.json: {len(item_ids)} valid items found: {sorted(list(item_ids))}")

    # 2. Load and parse damage_matrix.json
    dmg_file = data_dir / "damage_matrix.json"
    if not dmg_file.exists():
        log_error(errors, "damage_matrix.json", "File not found")
        return False

    with open(dmg_file, "r", encoding="utf-8") as f:
        dmg_data = json.load(f)

    damage_types = set(dmg_data.get("damage_types", []))
    armor_types = set(dmg_data.get("armor_types", []))
    multipliers = dmg_data.get("multipliers", {})

    for dt in damage_types:
        if dt not in multipliers:
            log_error(errors, "damage_matrix.json", f"Missing damage type in multipliers: {dt}")
            continue
        for at in armor_types:
            if at not in multipliers[dt]:
                log_error(errors, "damage_matrix.json", f"Missing multiplier for [{dt}][{at}]")
            else:
                val = multipliers[dt][at]
                if not isinstance(val, (int, float)) or val < 0.0:
                    log_error(errors, "damage_matrix.json", f"Multiplier [{dt}][{at}] must be >= 0, got: {val}")

    log_ok(f"damage_matrix.json: {len(damage_types)} damage types, {len(armor_types)} armor types validated")

    # 3. Load and parse buildings.json
    bld_file = data_dir / "buildings.json"
    if not bld_file.exists():
        log_error(errors, "buildings.json", "File not found")
        return False

    with open(bld_file, "r", encoding="utf-8") as f:
        bld_data = json.load(f)

    building_ids = set()
    for bld in bld_data.get("buildings", []):
        bid = bld.get("id")
        if not bid or not isinstance(bid, str):
            log_error(errors, "buildings.json", f"Invalid building id: {bid}")
        elif bid in building_ids:
            log_error(errors, "buildings.json", f"Duplicate building id: {bid}")
        else:
            building_ids.add(bid)

        hp = bld.get("max_health", 0)
        if not isinstance(hp, (int, float)) or hp <= 0:
            log_error(errors, "buildings.json", f"Building '{bid}' max_health must be > 0, got {hp}")

        build_time = bld.get("build_time_ticks", -1)
        if not isinstance(build_time, int) or build_time < 0:
            log_error(errors, "buildings.json", f"Building '{bid}' build_time_ticks must be >= 0, got {build_time}")

        size = bld.get("size_tiles", {})
        if size.get("width", 0) <= 0 or size.get("height", 0) <= 0:
            log_error(errors, "buildings.json", f"Building '{bid}' size_tiles dimensions must be > 0")

        # Validate cost
        for cost_entry in bld.get("cost", []):
            item_ref = cost_entry.get("item")
            count = cost_entry.get("count", 0)
            if item_ref not in item_ids:
                log_error(errors, "buildings.json", f"Building '{bid}' references unknown item '{item_ref}' in cost")
            if not isinstance(count, int) or count <= 0:
                log_error(errors, "buildings.json", f"Building '{bid}' cost count for '{item_ref}' must be > 0")

        # Validate ammo if turret
        spec = bld.get("specific_params", {})
        ammo_item = spec.get("ammo_item_id")
        if ammo_item and ammo_item not in item_ids:
            log_error(errors, "buildings.json", f"Building '{bid}' references unknown ammo_item_id '{ammo_item}'")

    log_ok(f"buildings.json: {len(building_ids)} valid buildings: {sorted(list(building_ids))}")

    # 4. Load and parse recipes.json
    recipes_file = data_dir / "recipes.json"
    if not recipes_file.exists():
        log_error(errors, "recipes.json", "File not found")
        return False

    with open(recipes_file, "r", encoding="utf-8") as f:
        rec_data = json.load(f)

    recipe_ids = set()
    for rec in rec_data.get("recipes", []):
        rid = rec.get("id")
        if not rid or not isinstance(rid, str):
            log_error(errors, "recipes.json", f"Invalid recipe id: {rid}")
        elif rid in recipe_ids:
            log_error(errors, "recipes.json", f"Duplicate recipe id: {rid}")
        else:
            recipe_ids.add(rid)

        bld_ref = rec.get("building")
        if bld_ref not in building_ids:
            log_error(errors, "recipes.json", f"Recipe '{rid}' references unknown building '{bld_ref}'")

        craft_time = rec.get("craft_time_ticks", 0)
        if not isinstance(craft_time, int) or craft_time <= 0:
            log_error(errors, "recipes.json", f"Recipe '{rid}' craft_time_ticks must be > 0, got {craft_time}")

        inputs = rec.get("inputs", [])
        if not inputs or not isinstance(inputs, list):
            log_error(errors, "recipes.json", f"Recipe '{rid}' must have non-empty inputs list")
        for inp in inputs:
            item_ref = inp.get("item")
            count = inp.get("count", 0)
            if item_ref not in item_ids:
                log_error(errors, "recipes.json", f"Recipe '{rid}' references unknown input item '{item_ref}'")
            if not isinstance(count, int) or count <= 0:
                log_error(errors, "recipes.json", f"Recipe '{rid}' input count for '{item_ref}' must be > 0")

        out = rec.get("output", {})
        out_item = out.get("item")
        out_count = out.get("count", 0)
        if out_item not in item_ids:
            log_error(errors, "recipes.json", f"Recipe '{rid}' references unknown output item '{out_item}'")
        if not isinstance(out_count, int) or out_count <= 0:
            log_error(errors, "recipes.json", f"Recipe '{rid}' output count must be > 0")

    log_ok(f"recipes.json: {len(recipe_ids)} valid recipes: {sorted(list(recipe_ids))}")

    # 5. Load and parse units.json
    units_file = data_dir / "units.json"
    if not units_file.exists():
        log_error(errors, "units.json", "File not found")
        return False

    with open(units_file, "r", encoding="utf-8") as f:
        units_data = json.load(f)

    unit_ids = set()
    for unit in units_data.get("units", []):
        uid = unit.get("id")
        if not uid or not isinstance(uid, str):
            log_error(errors, "units.json", f"Invalid unit id: {uid}")
        elif uid in unit_ids:
            log_error(errors, "units.json", f"Duplicate unit id: {uid}")
        else:
            unit_ids.add(uid)

        for numeric_key in ["max_health", "speed_tiles_per_sec", "attack_range_tiles", "damage_per_shot", "reload_ticks", "build_time_ticks"]:
            val = unit.get(numeric_key, 0)
            if not isinstance(val, (int, float)) or val <= 0:
                log_error(errors, "units.json", f"Unit '{uid}' {numeric_key} must be > 0, got: {val}")

        dmg_type = unit.get("damage_type")
        if dmg_type not in damage_types:
            log_error(errors, "units.json", f"Unit '{uid}' references unknown damage_type '{dmg_type}'")

        arm_type = unit.get("armor_type")
        if arm_type not in armor_types:
            log_error(errors, "units.json", f"Unit '{uid}' references unknown armor_type '{arm_type}'")

        # Validate cost
        for cost_entry in unit.get("cost", []):
            item_ref = cost_entry.get("item")
            count = cost_entry.get("count", 0)
            if item_ref not in item_ids:
                log_error(errors, "units.json", f"Unit '{uid}' references unknown item '{item_ref}' in cost")
            if not isinstance(count, int) or count <= 0:
                log_error(errors, "units.json", f"Unit '{uid}' cost count for '{item_ref}' must be > 0")

    log_ok(f"units.json: {len(unit_ids)} valid units: {sorted(list(unit_ids))}")

    # 6. Load and parse map_gen.json
    map_file = data_dir / "map_gen.json"
    if not map_file.exists():
        log_error(errors, "map_gen.json", "File not found")
        return False

    with open(map_file, "r", encoding="utf-8") as f:
        map_data = json.load(f)

    dims = map_data.get("map_dimensions", {})
    if dims.get("width_tiles", 0) <= 0 or dims.get("height_tiles", 0) <= 0 or dims.get("tile_size_pixels", 0) <= 0:
        log_error(errors, "map_gen.json", "Invalid map_dimensions")

    sim = map_data.get("simulation", {})
    if sim.get("ticks_per_second", 0) <= 0 or sim.get("max_match_ticks", 0) <= 0:
        log_error(errors, "map_gen.json", "Invalid simulation settings")

    log_ok("map_gen.json: dimensions and simulation parameters validated")

    # Result summary
    print("-" * 50)
    if errors:
        print(f"FAILED: {len(errors)} validation errors detected:\n")
        for err in errors:
            print(f"  ❌ {err}")
        return False
    else:
        print("SUCCESS: All data files are internally consistent and valid! ✨")
        return True


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent / "data"
    success = validate_data(base_dir)
    sys.exit(0 if success else 1)

