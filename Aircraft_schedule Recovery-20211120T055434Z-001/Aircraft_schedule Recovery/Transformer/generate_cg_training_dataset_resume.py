#!/usr/bin/env python
"""
Generate transformer training data (CSV) from column-generation trajectories.

Scope:
- Dates: 4, 6, 7, 8, 12 Nov (configurable)
- Scenarios: N disruption scenarios per aircraft per date
- Labels: all dual variables (dual1, dual2, dual3)
- Granularity: every CG iteration
- Output: CSV files

Resume mode:
- Skip scenarios before a global scenario index (default: 56)
- Append to existing CSV outputs by default
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class Flight:
    num: int
    aircraft: str
    orig: str
    dest: str
    dep: int
    arr: int
    dur: int


@dataclass
class Maintenance:
    ind: int
    aircraft: str
    airport: List[str]
    main_type: str
    start: int
    end: int


@dataclass
class Notam:
    ind: int
    airport: str
    main_type: str
    start: int
    end: int


@dataclass
class Aircraft:
    ind: int
    model_type: str
    start_airport: str
    start_time: int


@dataclass
class Penalty:
    ind: int
    flight: int
    cancel_cost: float
    per_hour_delay_cost: float


@dataclass
class Clubbing:
    ind: int
    f1: Flight
    f2: Flight
    dep: int
    arr: int
    dur: int
    cost: float


class Lof:
    def __init__(self, flights: List[object], avail_time_end: int, port_end: str, cost: float, info: str):
        self.flights = flights
        self.avail_time_end = avail_time_end
        self.port_end = port_end
        self.cost = cost
        self.red_cost = 0.0
        self.info = info

    def is_f(self, f: Flight) -> int:
        for i in self.flights:
            if i != "m" and i.num == f.num:
                return 1
        return 0

    def is_p(self, p: str) -> int:
        return 1 if p == self.port_end else 0

    def calc_red(self, dual1: Dict[int, float], dual2_: float, dual3: Dict[str, float]) -> float:
        dual_sum = 0.0
        for f in self.flights:
            if f != "m":
                dual_sum += dual1[f.num]
        dual_sum += dual2_
        dual_sum += dual3[self.port_end]
        self.red_cost = self.cost - dual_sum
        return self.red_cost


def parse_time_to_min(value) -> int:
    if pd.isna(value):
        return 0

    if hasattr(value, "hour") and hasattr(value, "minute"):
        return int(value.hour) * 60 + int(value.minute)

    try:
        dt = pd.to_datetime(value)
        return int(dt.hour) * 60 + int(dt.minute)
    except Exception:
        s = str(value)
        if len(s) >= 17 and s[12:14].isdigit() and s[15:17].isdigit():
            return int(s[12:14]) * 60 + int(s[15:17])
        raise ValueError(f"Unsupported time format: {value!r}")


def hour_min(t: int) -> str:
    h = int(t / 60)
    m = t % 60
    return f"{h}:{m}"


def read_required_columns(path: Path, columns: List[str]) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    return df[columns]


def ensure_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def check_runtime_dependencies() -> None:
    missing = []
    try:
        import openpyxl  # noqa: F401
    except Exception:
        missing.append("openpyxl")
    try:
        import docplex  # noqa: F401
    except Exception:
        missing.append("docplex")

    if missing:
        raise ImportError(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Install with: pip install openpyxl docplex"
        )


def resolve_existing_path(path_text: str) -> Path:
    """
    Resolve a path robustly for both terminal and notebook working directories.

    If absolute, it must exist.
    If relative, search from cwd and its parent chain.
    """
    p = Path(path_text)
    if p.is_absolute():
        if p.exists():
            return p
        raise FileNotFoundError(f"Required path not found: {p}")

    candidates = []
    cwd = Path.cwd()
    candidates.append((cwd / p))
    for parent in cwd.parents:
        candidates.append(parent / p)

    seen = set()
    for c in candidates:
        key = str(c).lower()
        if key in seen:
            continue
        seen.add(key)
        if c.exists():
            return c.resolve()

    raise FileNotFoundError(
        f"Required path not found from cwd='{cwd}': {p}. "
        f"Try absolute path or run from project root."
    )


def running_in_notebook() -> bool:
    try:
        from IPython import get_ipython  # type: ignore

        return get_ipython() is not None and "ipykernel" in sys.modules
    except Exception:
        return False


def resolve_output_dir(sample_dir: Path, output_dir_text: str) -> Path:
    """
    Resolve output directory relative to project root (not notebook cwd).
    Project root is inferred from sample_dir: <project>/Input Files/Sample 2a.
    """
    p = Path(output_dir_text)
    if p.is_absolute():
        return p.resolve()

    project_root = sample_dir.parents[1] if len(sample_dir.parents) >= 2 else sample_dir.parent
    return (project_root / p).resolve()


def load_flights(schedule_path: Path) -> Tuple[Dict[int, Flight], List[str], pd.DataFrame]:
    df = read_required_columns(schedule_path, ["TABBID", "TAIL", "DEP", "ARR", "RTDIST", "RTAIST"])
    rows = df.values.tolist()

    flight_obj_dict: Dict[int, Flight] = {}
    tails: List[str] = []
    for r in rows:
        num = int(r[0])
        tail = str(r[1]).strip()
        orig = str(r[2]).strip()
        dest = str(r[3]).strip()
        dep = parse_time_to_min(r[4])
        arr = parse_time_to_min(r[5])
        dur = arr - dep
        if dur < 0:
            dur += 1440
            arr += 1440

        flight_obj_dict[num] = Flight(
            num=num,
            aircraft=tail,
            orig=orig,
            dest=dest,
            dep=dep,
            arr=arr,
            dur=dur,
        )
        if tail not in tails:
            tails.append(tail)

    return flight_obj_dict, tails, df


def load_maintenance(path: Path) -> Dict[str, Maintenance]:
    df = pd.read_excel(path).dropna()
    maint_obj_dict: Dict[str, Maintenance] = {}
    for row in df.values.tolist():
        m = Maintenance(
            ind=int(row[0]),
            aircraft=str(row[1]).strip(),
            airport=str(row[2]).split(),
            main_type=str(row[3]).strip(),
            start=parse_time_to_min(row[4]),
            end=parse_time_to_min(row[5]),
        )
        maint_obj_dict[m.aircraft] = m
    return maint_obj_dict


def load_notam(path: Path) -> Dict[str, Notam]:
    df = pd.read_excel(path).dropna()
    notam_obj_dict: Dict[str, Notam] = {}
    for row in df.values.tolist():
        n = Notam(
            ind=int(row[0]),
            airport=str(row[1]).strip(),
            main_type=str(row[2]).strip(),
            start=parse_time_to_min(row[3]),
            end=parse_time_to_min(row[4]),
        )
        notam_obj_dict[n.airport] = n
    return notam_obj_dict


def load_penalties(path: Path) -> Dict[int, Penalty]:
    df = pd.read_excel(path).dropna()
    pen_obj_dict: Dict[int, Penalty] = {}
    for row in df.values.tolist():
        p = Penalty(
            ind=int(row[0]),
            flight=int(row[1]),
            cancel_cost=float(row[2]),
            per_hour_delay_cost=float(row[3]),
        )
        pen_obj_dict[p.flight] = p
    return pen_obj_dict


def build_airport_list(flight_obj_dict: Dict[int, Flight]) -> List[str]:
    airports: List[str] = []
    for f in flight_obj_dict.values():
        if f.orig not in airports:
            airports.append(f.orig)
        if f.dest not in airports:
            airports.append(f.dest)
    return airports


def build_startflights(flight_obj_dict: Dict[int, Flight], airports: List[str]) -> Dict[str, List[Flight]]:
    startflights = {a: [] for a in airports}
    for f in flight_obj_dict.values():
        startflights[f.orig].append(f)
    return startflights


def load_start_objects(
    start_available_path: Path,
    tails: List[str],
    flight_obj_dict: Dict[int, Flight],
    df_schedule: pd.DataFrame,
    disrupted_tail: str,
    disrupted_origin: str,
    disruption_till: int,
) -> Dict[str, Aircraft]:
    df = pd.read_excel(start_available_path).dropna()
    rows = df.values.tolist()
    start_obj_dict: Dict[str, Aircraft] = {}

    for row in rows:
        a = Aircraft(
            ind=int(row[0]),
            model_type=str(row[1]).strip(),
            start_airport=str(row[2]).strip(),
            start_time=int(row[3]),
        )
        start_obj_dict[a.model_type] = a

    if disrupted_tail in tails:
        start_obj_dict[disrupted_tail] = Aircraft(
            ind=999999,
            model_type=disrupted_tail,
            start_airport=disrupted_origin,
            start_time=int(disruption_till),
        )

    fc: Dict[str, int] = {}
    for c in tails:
        fsc = [fid for fid, f in flight_obj_dict.items() if f.aircraft == c]
        if not fsc:
            continue
        fc[c] = min(fsc, key=lambda fid: df_schedule.loc[df_schedule.TABBID == fid, "RTDIST"].values)

    ct = len(start_obj_dict.keys())
    for c in tails:
        if c not in start_obj_dict and c in fc:
            start_obj_dict[c] = Aircraft(
                ind=ct,
                model_type=c,
                start_airport=flight_obj_dict[fc[c]].orig,
                start_time=60,
            )
            ct += 1

    return start_obj_dict


def load_clubbing(path: Path, flight_obj_dict: Dict[int, Flight], airports: List[str]) -> Dict[str, List[Clubbing]]:
    df = pd.read_excel(path).dropna()
    rows = df.values.tolist()
    start_club = {a: [] for a in airports}

    for row in rows:
        f1 = flight_obj_dict[int(row[1])]
        f2 = flight_obj_dict[int(row[2])]
        dep = parse_time_to_min(row[3])
        arr = parse_time_to_min(row[4])
        dur = arr - dep
        c = Clubbing(
            ind=int(row[0]),
            f1=f1,
            f2=f2,
            dep=dep,
            arr=arr,
            dur=dur,
            cost=float(row[5]),
        )
        start_club[f1.orig].append(c)

    return start_club


def build_initial_lof(
    start_obj_dict: Dict[str, Aircraft],
    flight_obj_dict: Dict[int, Flight],
    maint_obj_dict: Dict[str, Maintenance],
    notam_obj_dict: Dict[str, Notam],
    df_schedule: pd.DataFrame,
) -> Dict[str, List[Lof]]:
    flights_per_aircraft: Dict[str, List[int]] = {}
    for c in start_obj_dict.keys():
        lc = [fid for fid, f in flight_obj_dict.items() if f.aircraft == c]
        lc.sort(key=lambda fid: df_schedule.loc[df_schedule.TABBID == fid, "RTDIST"].values)
        flights_per_aircraft[c] = lc

    pos_lof_c: Dict[str, List[Lof]] = {}
    mark_c: List[str] = []

    for c in start_obj_dict.keys():
        l = Lof([], start_obj_dict[c].start_time, start_obj_dict[c].start_airport, 0.0, "")

        for fid in flights_per_aircraft[c][:]:
            f = flight_obj_dict[fid]

            if c in maint_obj_dict and l.avail_time_end + 180 > maint_obj_dict[c].start and "m" not in l.flights:
                if l.port_end in maint_obj_dict[c].airport:
                    l = Lof(
                        l.flights + ["m"],
                        maint_obj_dict[c].end,
                        l.port_end,
                        l.cost,
                        l.info + f"\n Maintenance:{maint_obj_dict[c].end-maint_obj_dict[c].start} min",
                    )

            max_time = l.avail_time_end + f.dur + 30 if l.avail_time_end > f.dep else f.arr + 30

            if l.port_end in notam_obj_dict:
                n = notam_obj_dict[l.port_end]
                if max_time - (f.dur + 30) >= n.start and max_time - (f.dur + 30) <= n.end:
                    max_time = n.end + f.dur + 30

            if f.dest in notam_obj_dict:
                n = notam_obj_dict[f.dest]
                if l.avail_time_end > f.dep:
                    if l.avail_time_end + f.dur >= n.start and l.avail_time_end + f.dur <= n.end:
                        t_av = n.end + 30
                        if t_av > max_time:
                            max_time = t_av
                else:
                    if f.arr >= n.start and f.arr <= n.end:
                        t_av = n.end + 30
                        if t_av > max_time:
                            max_time = t_av

            if max_time - 30 > 27 * 60:
                mark_c.append(c)
                break

            l = Lof(
                l.flights + [f],
                max_time,
                f.dest,
                l.cost + 20 * (max_time - f.arr - 30),
                l.info
                + "\n"
                + f"{fid} {f.orig} {f.dest} {hour_min(max_time - f.dur - 30)} {hour_min(max_time - 30)}",
            )

        if c not in mark_c:
            pos_lof_c[c] = [l]

    for c in mark_c:
        pos_lof_c[c] = [
            Lof([], start_obj_dict[c].start_time, start_obj_dict[c].start_airport, 28800 * 4, " ")
        ]

    return pos_lof_c


def check_conditions(f: Flight, airplane_avail_time: int) -> bool:
    return f.dur + airplane_avail_time < 27 * 60


def create_next_l(
    l: Lof,
    f: Flight,
    notam_obj_dict: Dict[str, Notam],
    mode: int,
    dual1: Dict[int, float],
    dual2_: float,
    dual3: Dict[str, float],
) -> Optional[Lof]:
    if mode == 1:
        max_time = 0
        if l.port_end in notam_obj_dict:
            n = notam_obj_dict[l.port_end]
            if l.avail_time_end >= n.start and l.avail_time_end <= n.end:
                max_time = n.end + f.dur + 30
            else:
                max_time = l.avail_time_end + f.dur + 30
        if f.dest in notam_obj_dict:
            n = notam_obj_dict[f.dest]
            if l.avail_time_end + f.dur >= n.start and l.avail_time_end + f.dur <= n.end:
                t_av = n.end + 30
                if t_av > max_time:
                    max_time = t_av
            else:
                max_time = max(l.avail_time_end + f.dur + 30, max_time)
        if l.port_end not in notam_obj_dict and f.dest not in notam_obj_dict:
            max_time = l.avail_time_end + f.dur + 30
        new_l = Lof(
            l.flights + [f],
            max_time,
            f.dest,
            l.cost + 20 * (max_time - f.arr - 30),
            l.info
            + "\n"
            + f"{f.num} {f.orig} {f.dest} {hour_min(max_time - f.dur - 30)} {hour_min(max_time - 30)}",
        )
    else:
        max_time = 0
        if f.orig in notam_obj_dict:
            n = notam_obj_dict[f.orig]
            if f.dep >= n.start and f.dep <= n.end:
                max_time = n.end + f.dur + 30
            else:
                max_time = f.arr + 30
        if f.dest in notam_obj_dict:
            n = notam_obj_dict[f.dest]
            if f.dep + f.dur >= n.start and f.dep + f.dur <= n.end:
                t_av = n.end + 30
                if t_av > max_time:
                    max_time = t_av
            else:
                max_time = max(f.arr + 30, max_time)
        if f.orig not in notam_obj_dict and f.dest not in notam_obj_dict:
            max_time = f.arr + 30
        new_l = Lof(
            l.flights + [f],
            max_time,
            f.dest,
            l.cost + 20 * (max_time - f.arr - 30),
            l.info
            + "\n"
            + f"{f.num} {f.orig} {f.dest} {hour_min(max_time - f.dur - 30)} {hour_min(max_time - 30)}",
        )

    if max_time > 27 * 60:
        return None

    new_l.calc_red(dual1, dual2_, dual3)
    return new_l


def create_next_l2(
    l: Lof,
    c: Clubbing,
    notam_obj_dict: Dict[str, Notam],
    mode: int,
    dual1: Dict[int, float],
    dual2_: float,
    dual3: Dict[str, float],
) -> Optional[Lof]:
    if mode == 1:
        max_time = 0
        if l.port_end in notam_obj_dict:
            n = notam_obj_dict[l.port_end]
            if l.avail_time_end >= n.start and l.avail_time_end <= n.end:
                max_time = n.end + c.dur + 30
            else:
                max_time = l.avail_time_end + c.dur + 30
        if c.f2.dest in notam_obj_dict:
            n = notam_obj_dict[c.f2.dest]
            if l.avail_time_end + c.dur >= n.start and l.avail_time_end + c.dur <= n.end:
                t_av = n.end + 30
                if t_av > max_time:
                    max_time = t_av
            else:
                max_time = max(l.avail_time_end + c.dur + 30, max_time)
        if l.port_end not in notam_obj_dict and c.f2.dest not in notam_obj_dict:
            max_time = l.avail_time_end + c.dur + 30
        new_l = Lof(
            l.flights + [c.f1, c.f2],
            max_time,
            c.f2.dest,
            l.cost + 40 * (max_time - c.arr - 30) + c.cost,
            l.info
            + "\n"
            + f"{c.f1.num}-{c.f2.num} {c.f1.orig} {c.f2.dest} {hour_min(max_time - c.dur - 30)} {hour_min(max_time - 30)}",
        )
    else:
        max_time = 0
        if c.f1.orig in notam_obj_dict:
            n = notam_obj_dict[c.f1.orig]
            if c.dep >= n.start and c.dep <= n.end:
                max_time = n.end + c.dur + 30
            else:
                max_time = c.f1.arr + 30
        if c.f2.dest in notam_obj_dict:
            n = notam_obj_dict[c.f2.dest]
            if c.dep + c.dur >= n.start and c.dep + c.dur <= n.end:
                t_av = n.end + 30
                if t_av > max_time:
                    max_time = t_av
            else:
                max_time = max(c.arr + 30, max_time)
        if c.f1.orig not in notam_obj_dict and c.f2.dest not in notam_obj_dict:
            max_time = c.arr + 30
        new_l = Lof(
            l.flights + [c.f1, c.f2],
            max_time,
            c.f2.dest,
            l.cost + 40 * (max_time - c.arr - 30) + c.cost,
            l.info
            + "\n"
            + f"{c.f1.num}-{c.f2.num} {c.f1.orig} {c.f2.dest} {hour_min(max_time - c.dur - 30)} {hour_min(max_time - 30)}",
        )

    if max_time > 27 * 60:
        return None

    new_l.calc_red(dual1, dual2_, dual3)
    return new_l


def domination(lofs: List[Lof]) -> List[Lof]:
    if len(lofs) == 0:
        return []
    non_dom: List[Lof] = []
    port_end = sorted(set(l.port_end for l in lofs))
    for p in port_end:
        l_best: List[Lof] = []
        for l in lofs:
            if l.port_end != p:
                continue
            flag = True
            mark: List[Lof] = []
            for l2 in l_best:
                if l2.red_cost < l.red_cost and l2.avail_time_end < l.avail_time_end:
                    flag = False
                elif l2.red_cost > l.red_cost and l2.avail_time_end > l.avail_time_end:
                    mark.append(l2)
            for m in mark:
                l_best.remove(m)
            if flag:
                l_best.append(l)
        non_dom.extend(l_best)
    return non_dom


def create_lofs_for_aircraft(
    aircraft_id: str,
    start_obj: Aircraft,
    startflights: Dict[str, List[Flight]],
    start_club: Dict[str, List[Clubbing]],
    notam_obj_dict: Dict[str, Notam],
    maint_obj_dict: Dict[str, Maintenance],
    dual1: Dict[int, float],
    dual2: Dict[str, float],
    dual3: Dict[str, float],
) -> Optional[Lof]:
    lofs = [Lof([], start_obj.start_time, start_obj.start_airport, 0.0, " ")]
    backup: List[Lof] = []
    dual2_ = dual2[aircraft_id]

    while True:
        if not lofs:
            break
        next_lofs = lofs[:]
        changed = False

        for l in lofs:
            extended = False

            if (
                aircraft_id in maint_obj_dict
                and l.avail_time_end + 900 > maint_obj_dict[aircraft_id].start
                and "m" not in l.flights
            ):
                maint = maint_obj_dict[aircraft_id]
                if l.port_end in maint.airport:
                    if l.avail_time_end - 30 > maint.start:
                        if l in next_lofs:
                            next_lofs.remove(l)
                        continue
                    if l.avail_time_end + 300 > maint.start:
                        new_l = Lof(
                            l.flights + ["m"],
                            maint.end,
                            l.port_end,
                            l.cost,
                            l.info + f"\n Maintenance:{maint.end-maint.start} min",
                        )
                        next_lofs.append(new_l)
                        if l in next_lofs:
                            next_lofs.remove(l)
                        changed = True
                        continue
                    new_l = Lof(
                        l.flights + ["m"],
                        maint.end,
                        l.port_end,
                        l.cost,
                        l.info + f"\n Maintenance:{maint.end-maint.start} min",
                    )
                    next_lofs.append(new_l)

            for f in startflights.get(l.port_end, []):
                if (
                    f.dur + l.avail_time_end < 27 * 60
                    and l.avail_time_end - f.dep >= 0
                    and l.is_f(f) == 0
                    and check_conditions(f, l.avail_time_end)
                ):
                    new_l = create_next_l(l, f, notam_obj_dict, 1, dual1, dual2_, dual3)
                    if new_l is not None:
                        next_lofs.append(new_l)
                        extended = True
                        changed = True
                elif (
                    f.dur + f.dep < 27 * 60
                    and l.avail_time_end - f.dep <= 0
                    and l.is_f(f) == 0
                    and check_conditions(f, f.dep)
                ):
                    new_l = create_next_l(l, f, notam_obj_dict, 2, dual1, dual2_, dual3)
                    if new_l is not None:
                        next_lofs.append(new_l)
                        extended = True
                        changed = True

            for c in start_club.get(l.port_end, []):
                if (
                    c.dur + l.avail_time_end < 27 * 60
                    and l.avail_time_end - c.dep >= 0
                    and l.is_f(c.f1) == 0
                    and l.is_f(c.f2) == 0
                    and check_conditions(c.f1, l.avail_time_end)
                    and check_conditions(c.f2, l.avail_time_end)
                ):
                    new_l = create_next_l2(l, c, notam_obj_dict, 1, dual1, dual2_, dual3)
                    if new_l is not None:
                        next_lofs.append(new_l)
                        extended = True
                        changed = True
                elif (
                    c.dur + c.dep < 27 * 60
                    and l.avail_time_end - c.dep <= 0
                    and l.is_f(c.f1) == 0
                    and l.is_f(c.f2) == 0
                    and check_conditions(c.f1, c.dep)
                    and check_conditions(c.f2, c.dep)
                ):
                    new_l = create_next_l2(l, c, notam_obj_dict, 2, dual1, dual2_, dual3)
                    if new_l is not None:
                        next_lofs.append(new_l)
                        extended = True
                        changed = True

            if extended:
                if l in next_lofs:
                    next_lofs.remove(l)
                if len(l.flights) >= 3:
                    backup.append(l)

        if not changed:
            break
        lofs = domination(next_lofs)

    all_lofs = lofs + backup
    if not all_lofs:
        return None
    return min(all_lofs, key=lambda x: x.red_cost)


def subproblem(
    pos_lof_c: Dict[str, List[Lof]],
    start_obj_dict: Dict[str, Aircraft],
    startflights: Dict[str, List[Flight]],
    start_club: Dict[str, List[Clubbing]],
    notam_obj_dict: Dict[str, Notam],
    maint_obj_dict: Dict[str, Maintenance],
    dual1: Dict[int, float],
    dual2: Dict[str, float],
    dual3: Dict[str, float],
) -> Dict[str, List[Lof]]:
    out: Dict[str, List[Lof]] = {}
    for aircraft_id in pos_lof_c.keys():
        best = create_lofs_for_aircraft(
            aircraft_id=aircraft_id,
            start_obj=start_obj_dict[aircraft_id],
            startflights=startflights,
            start_club=start_club,
            notam_obj_dict=notam_obj_dict,
            maint_obj_dict=maint_obj_dict,
            dual1=dual1,
            dual2=dual2,
            dual3=dual3,
        )
        out[aircraft_id] = [best] if best is not None else []
    return out


def master_problem(
    pos_lof_c: Dict[str, List[Lof]],
    flight_obj_dict: Dict[int, Flight],
    airport_obj_dict: Dict[str, int],
    cancel_cost: float = 28800.0,
) -> Tuple[List[float], List[float], List[float], float]:
    try:
        from docplex.mp.model import Model
    except ImportError as exc:
        raise ImportError(
            "docplex is required to run column generation. Install with: pip install docplex"
        ) from exc

    mdl = Model(name="mdl")

    dims: List[Tuple[str, Lof]] = []
    for a in list(pos_lof_c.keys()):
        for l in pos_lof_c[a]:
            dims.append((a, l))

    x = mdl.continuous_var_dict(dims, lb=0, name="x")
    y = mdl.continuous_var_dict(list(flight_obj_dict.keys()), lb=0, name="y")

    c1 = []
    c2 = []
    c3 = []

    for a in list(pos_lof_c.keys()):
        c2.append(mdl.sum(x[(a, l)] for l in pos_lof_c[a]) <= 1)
        mdl.add(c2[-1])

    for f in list(flight_obj_dict.keys()):
        c1.append(
            mdl.sum(
                x[(a, l)] * l.is_f(flight_obj_dict[f])
                for a in list(pos_lof_c.keys())
                for l in pos_lof_c[a]
            )
            + y[f]
            == 1
        )
        mdl.add(c1[-1])

    for p in list(airport_obj_dict.keys()):
        c3.append(
            mdl.sum(
                x[(a, l)] * l.is_p(p)
                for a in list(pos_lof_c.keys())
                for l in pos_lof_c[a]
            )
            == airport_obj_dict[p]
        )
        mdl.add(c3[-1])

    mdl.minimize(
        mdl.sum(x[(c, l)] * l.cost for (c, l) in dims)
        + mdl.sum(y[f] * cancel_cost for f in flight_obj_dict.keys())
    )

    sol = mdl.solve()
    if sol is None:
        raise RuntimeError("Master problem failed to solve.")

    objective = float(sol.get_objective_value())
    dual1 = mdl.dual_values(c1)
    dual2 = mdl.dual_values(c2)
    dual3 = mdl.dual_values(c3)
    mdl.end()

    return dual1, dual2, dual3, objective


def build_dynamic_maps(
    pos_lof_c: Dict[str, List[Lof]],
    flight_obj_dict: Dict[int, Flight],
) -> Tuple[Dict[int, int], Dict[str, int]]:
    flight_covered: Dict[int, int] = {fid: 0 for fid in flight_obj_dict.keys()}
    airport_end_counts: Dict[str, int] = {}

    for loff_list in pos_lof_c.values():
        for lof in loff_list:
            airport_end_counts[lof.port_end] = airport_end_counts.get(lof.port_end, 0) + 1
            for f in lof.flights:
                if f == "m":
                    continue
                flight_covered[f.num] = 1
    return flight_covered, airport_end_counts


def run_single_scenario(
    sample_dir: Path,
    schedule_filename: str,
    disrupted_tail: str,
    disrupted_origin: str,
    disruption_till: int,
    max_iterations: int,
    scenario_key: str,
    writers: Dict[str, csv.writer],
    files: Optional[Dict[str, object]] = None,
) -> None:
    schedule_path = sample_dir / schedule_filename
    ensure_file(schedule_path)

    maint_path = sample_dir / "MaintenaneSchedule2June.xlsx"
    notam_path = sample_dir / "Notam_airportClosure.xlsx"
    start_path = sample_dir / "StartAvailable.xlsx"
    penalty_path = sample_dir / "Penalties.xlsx"
    clubbing_path = sample_dir / "Clubbing.xlsx"

    for p in [maint_path, notam_path, start_path, penalty_path, clubbing_path]:
        ensure_file(p)

    flight_obj_dict, tails, df_schedule = load_flights(schedule_path)
    maint_obj_dict = load_maintenance(maint_path)
    notam_obj_dict = load_notam(notam_path)
    _ = load_penalties(penalty_path)
    airports = build_airport_list(flight_obj_dict)
    start_obj_dict = load_start_objects(
        start_available_path=start_path,
        tails=tails,
        flight_obj_dict=flight_obj_dict,
        df_schedule=df_schedule,
        disrupted_tail=disrupted_tail,
        disrupted_origin=disrupted_origin,
        disruption_till=disruption_till,
    )
    startflights = build_startflights(flight_obj_dict, airports)
    start_club = load_clubbing(clubbing_path, flight_obj_dict, airports)
    pos_lof_c = build_initial_lof(
        start_obj_dict=start_obj_dict,
        flight_obj_dict=flight_obj_dict,
        maint_obj_dict=maint_obj_dict,
        notam_obj_dict=notam_obj_dict,
        df_schedule=df_schedule,
    )

    airport_obj_dict = {a: 0 for a in airports}
    airport_obj_lis = [a for a in airport_obj_dict.keys() if a in airports]

    return_cost = -10000.0
    iteration = 0

    while return_cost < 0 and iteration < max_iterations:
        print(f"[ITER-START] {scenario_key} iter={iteration}")
        mp_t0 = time.time()
        d1, d2, d3, objective = master_problem(pos_lof_c, flight_obj_dict, airport_obj_dict)
        mp_t1 = time.time()

        dual1 = {}
        dual2 = {}
        dual3 = {}

        flight_ids = list(flight_obj_dict.keys())
        aircraft_ids = list(pos_lof_c.keys())

        for fid in flight_ids:
            dual1[fid] = float(d1[flight_ids.index(fid)])
        for aid in aircraft_ids:
            dual2[aid] = float(d2[aircraft_ids.index(aid)])
        for a in airport_obj_dict.keys():
            if a in airport_obj_lis:
                dual3[a] = float(d3[airport_obj_lis.index(a)])
            else:
                dual3[a] = 0.0

        flight_covered, airport_end_counts = build_dynamic_maps(pos_lof_c, flight_obj_dict)

        sp_t0 = time.time()
        added_pos_lof = subproblem(
            pos_lof_c=pos_lof_c,
            start_obj_dict=start_obj_dict,
            startflights=startflights,
            start_club=start_club,
            notam_obj_dict=notam_obj_dict,
            maint_obj_dict=maint_obj_dict,
            dual1=dual1,
            dual2=dual2,
            dual3=dual3,
        )
        sp_t1 = time.time()

        new_negative_columns = 0
        return_cost = 0.0
        for aid in aircraft_ids:
            if len(added_pos_lof[aid]) > 0 and added_pos_lof[aid][0].red_cost < 0:
                pos_lof_c[aid].append(added_pos_lof[aid][0])
                new_negative_columns += 1
            if len(added_pos_lof[aid]) > 0 and added_pos_lof[aid][0].red_cost < return_cost:
                return_cost = added_pos_lof[aid][0].red_cost

        total_columns = sum(len(v) for v in pos_lof_c.values())

        writers["iteration_metrics"].writerow(
            [
                scenario_key,
                schedule_filename,
                disrupted_tail,
                disrupted_origin,
                disruption_till,
                iteration,
                objective,
                return_cost,
                mp_t1 - mp_t0,
                sp_t1 - sp_t0,
                total_columns,
                new_negative_columns,
            ]
        )

        for fid in flight_ids:
            f = flight_obj_dict[fid]
            writers["dual_labels"].writerow(
                [scenario_key, schedule_filename, iteration, "dual1", fid, dual1[fid]]
            )
            writers["flight_features"].writerow(
                [
                    scenario_key,
                    schedule_filename,
                    iteration,
                    fid,
                    f.aircraft,
                    f.orig,
                    f.dest,
                    f.dep,
                    f.arr,
                    f.dur,
                    1 if f.aircraft == disrupted_tail else 0,
                    flight_covered.get(fid, 0),
                ]
            )

        for aid in aircraft_ids:
            a = start_obj_dict[aid]
            maint = maint_obj_dict.get(aid)
            writers["dual_labels"].writerow(
                [scenario_key, schedule_filename, iteration, "dual2", aid, dual2[aid]]
            )
            writers["aircraft_features"].writerow(
                [
                    scenario_key,
                    schedule_filename,
                    iteration,
                    aid,
                    a.start_airport,
                    a.start_time,
                    1 if maint is not None else 0,
                    maint.start if maint is not None else "",
                    maint.end if maint is not None else "",
                    len(pos_lof_c[aid]),
                ]
            )

        for airport in airport_obj_dict.keys():
            n = notam_obj_dict.get(airport)
            writers["dual_labels"].writerow(
                [scenario_key, schedule_filename, iteration, "dual3", airport, dual3[airport]]
            )
            writers["airport_features"].writerow(
                [
                    scenario_key,
                    schedule_filename,
                    iteration,
                    airport,
                    1 if n is not None else 0,
                    n.start if n is not None else "",
                    n.end if n is not None else "",
                    airport_end_counts.get(airport, 0),
                ]
            )

        print(
            f"[ITER] {scenario_key} iter={iteration} "
            f"obj={objective:.3f} min_rc={return_cost:.3f} cols={total_columns} "
            f"new_cols={new_negative_columns}"
        )

        if files is not None:
            flush_files(files)

        iteration += 1


def build_disruption_candidates(schedule_path: Path) -> List[Tuple[str, str, int]]:
    df = read_required_columns(schedule_path, ["TAIL", "DEP", "RTDIST"])
    rows = df.values.tolist()
    seen = set()
    out: List[Tuple[str, str, int]] = []
    for r in rows:
        tail = str(r[0]).strip()
        if tail in seen:
            continue
        seen.add(tail)
        origin = str(r[1]).strip()
        start_time = parse_time_to_min(r[2])
        out.append((tail, origin, start_time))
    return out


def parse_dates(date_text: str) -> List[int]:
    vals = []
    for p in date_text.split(","):
        p = p.strip()
        if not p:
            continue
        vals.append(int(p))
    return vals


def schedule_filename(day: int) -> str:
    return f"Flight Schedule {day} Nov.xlsx"


def init_writers(output_dir: Path, append_output: bool = False) -> Tuple[Dict[str, csv.writer], Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_specs = {
        "scenario_manifest": (
            "scenario_manifest.csv",
            ["scenario_key", "schedule_filename", "aircraft", "origin", "disruption_till", "seed_index"],
        ),
        "iteration_metrics": (
            "iteration_metrics.csv",
            [
                "scenario_key",
                "schedule_filename",
                "aircraft",
                "origin",
                "disruption_till",
                "iteration",
                "master_objective",
                "min_reduced_cost",
                "master_time_sec",
                "subproblem_time_sec",
                "total_columns",
                "new_negative_columns",
            ],
        ),
        "dual_labels": (
            "dual_labels.csv",
            ["scenario_key", "schedule_filename", "iteration", "dual_group", "entity_id", "dual_value"],
        ),
        "flight_features": (
            "flight_features.csv",
            [
                "scenario_key",
                "schedule_filename",
                "iteration",
                "flight_id",
                "aircraft",
                "origin",
                "destination",
                "dep_min",
                "arr_min",
                "duration_min",
                "is_disrupted_aircraft",
                "covered_in_current_columns",
            ],
        ),
        "aircraft_features": (
            "aircraft_features.csv",
            [
                "scenario_key",
                "schedule_filename",
                "iteration",
                "aircraft",
                "start_airport",
                "start_time",
                "has_maintenance",
                "maintenance_start",
                "maintenance_end",
                "candidate_columns_count",
            ],
        ),
        "airport_features": (
            "airport_features.csv",
            [
                "scenario_key",
                "schedule_filename",
                "iteration",
                "airport",
                "has_notam",
                "notam_start",
                "notam_end",
                "lof_end_count",
            ],
        ),
    }

    files: Dict[str, object] = {}
    writers: Dict[str, csv.writer] = {}

    for key, (filename, header) in csv_specs.items():
        path = output_dir / filename
        exists_and_nonempty = path.exists() and path.stat().st_size > 0
        mode = "a" if append_output else "w"
        fh = open(path, mode, newline="", encoding="utf-8", buffering=1)
        writer = csv.writer(fh)
        files[key] = fh
        writers[key] = writer

        if (not append_output) or (not exists_and_nonempty):
            writer.writerow(header)
            try:
                fh.flush()
            except Exception:
                pass

    return writers, files


def close_files(files: Dict[str, object]) -> None:
    for f in files.values():
        try:
            f.close()
        except Exception:
            pass


def flush_files(files: Dict[str, object]) -> None:
    for f in files.values():
        try:
            f.flush()
        except Exception:
            pass


def detect_next_scenario_index(output_dir: Path) -> int:
    """
    Auto-detect the next global scenario index using scenario_manifest.csv.
    Returns 1 when no prior output exists.
    """
    manifest_path = output_dir / "scenario_manifest.csv"
    if (not manifest_path.exists()) or manifest_path.stat().st_size == 0:
        return 1

    try:
        scenario_rows = 0
        with open(manifest_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            for idx, row in enumerate(reader):
                if not row or all((str(c).strip() == "") for c in row):
                    continue
                # Skip header line
                if idx == 0:
                    continue
                scenario_rows += 1
        return max(1, scenario_rows + 1)
    except Exception as exc:
        print(f"[WARN] Failed to auto-detect from {manifest_path}: {exc}. Falling back to scenario 1.")
        return 1


def find_resume_index_for_tail(
    sample_dir: Path,
    dates: List[int],
    scenarios_per_aircraft: int,
    start_tail: str,
    start_date: int = 0,
) -> int:
    """
    Return global 1-based scenario index for the first scenario of `start_tail`.
    If start_date > 0, restrict match to that date.
    """
    target_tail = start_tail.strip().upper()
    if not target_tail:
        raise ValueError("start_tail is empty.")

    global_idx = 0
    for d in dates:
        sched = schedule_filename(d)
        sched_path = sample_dir / sched
        ensure_file(sched_path)
        candidates = build_disruption_candidates(sched_path)
        for tail, _origin, _start_t in candidates:
            for k in range(scenarios_per_aircraft):
                global_idx += 1
                if k == 0 and tail.upper() == target_tail and (start_date <= 0 or d == start_date):
                    return global_idx

    date_msg = f" on {start_date} Nov" if start_date > 0 else ""
    raise ValueError(f"Could not find start_tail='{start_tail}'{date_msg} in scenario stream.")


def _filter_csv_by_prefix(csv_path: Path, prefixes: List[str]) -> int:
    if (not csv_path.exists()) or csv_path.stat().st_size == 0:
        return 0

    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return 0

    header = rows[0]
    kept = [header]
    removed = 0
    for row in rows[1:]:
        if not row:
            continue
        scenario_key = str(row[0])
        if any(scenario_key.startswith(p) for p in prefixes):
            removed += 1
        else:
            kept.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows(kept)
    return removed


def purge_existing_outputs_for_prefixes(output_dir: Path, prefixes: List[str]) -> None:
    """
    Remove previously written rows whose scenario_key starts with any prefix.
    Applies to all output CSVs; keeps headers.
    """
    csv_files = [
        "scenario_manifest.csv",
        "iteration_metrics.csv",
        "dual_labels.csv",
        "flight_features.csv",
        "aircraft_features.csv",
        "airport_features.csv",
    ]
    for name in csv_files:
        removed = _filter_csv_by_prefix(output_dir / name, prefixes)
        if removed > 0:
            print(f"[INFO] Removed {removed} rows from {name} for prefixes={prefixes}")


def run(args: argparse.Namespace) -> None:
    sample_dir = resolve_existing_path(args.sample_dir)
    output_dir = resolve_output_dir(sample_dir, args.output_dir)
    dates = parse_dates(args.dates)
    rng = random.Random(args.seed)
    auto_detect = bool(int(args.auto_detect_next_scenario))
    requested_resume = int(args.resume_from_scenario)
    start_tail = str(args.start_tail).strip()
    start_date = int(args.start_date)
    overwrite_tail_output = bool(int(args.overwrite_tail_output))
    append_output = True
    check_runtime_dependencies()

    print(f"[INFO] Using sample_dir: {sample_dir}")
    if int(args.append_output) != 1:
        print("[WARN] append_output is forced to 1 in resume pipeline to avoid overwriting existing CSVs.")

    detected_resume = detect_next_scenario_index(output_dir) if auto_detect else 1
    if auto_detect:
        if requested_resume > 0:
            # Never go behind detected index to prevent duplicates by default.
            resume_from = max(requested_resume, detected_resume)
            if resume_from != requested_resume:
                print(
                    f"[INFO] requested resume_from_scenario={requested_resume} is behind detected "
                    f"next index {detected_resume}. Using {resume_from}."
                )
        else:
            resume_from = detected_resume
    else:
        resume_from = max(requested_resume, 1)

    if start_tail:
        tail_resume = find_resume_index_for_tail(
            sample_dir=sample_dir,
            dates=dates,
            scenarios_per_aircraft=int(args.scenarios_per_aircraft),
            start_tail=start_tail,
            start_date=start_date,
        )
        resume_from = tail_resume
        print(
            f"[INFO] start_tail override active: start_tail={start_tail}, "
            f"start_date={start_date if start_date > 0 else 'any'}, resume_from_scenario={resume_from}"
        )

        if overwrite_tail_output:
            if start_date > 0:
                prefixes = [f"{start_date}Nov__{start_tail}__"]
            else:
                prefixes = [f"{d}Nov__{start_tail}__" for d in dates]
            purge_existing_outputs_for_prefixes(output_dir, prefixes)
        else:
            print("[WARN] overwrite_tail_output=0. Existing rows for start_tail will not be removed.")

    print(
        f"[INFO] auto_detect_next_scenario={int(auto_detect)}, "
        f"detected_next={detected_resume}, resume_from_scenario={resume_from}, append_output=1"
    )

    writers, files = init_writers(output_dir, append_output=append_output)
    scenario_count = 0
    skipped_count = 0
    global_scenario_index = 0
    first_run_key = None

    try:
        for d in dates:
            sched = schedule_filename(d)
            sched_path = sample_dir / sched
            ensure_file(sched_path)

            candidates = build_disruption_candidates(sched_path)
            if not candidates:
                print(f"[WARN] No aircraft candidates found in {sched}")
                continue

            print(f"[INFO] Date {d} Nov: {len(candidates)} aircraft, {args.scenarios_per_aircraft} scenarios each")

            for tail, origin, start_t in candidates:
                for k in range(args.scenarios_per_aircraft):
                    global_scenario_index += 1
                    disrup_till = rng.randint(int(start_t), int(args.end_time))
                    scenario_key = f"{d}Nov__{tail}__S{k+1}"

                    if global_scenario_index < resume_from:
                        skipped_count += 1
                        continue

                    if first_run_key is None:
                        first_run_key = scenario_key

                    writers["scenario_manifest"].writerow(
                        [scenario_key, sched, tail, origin, disrup_till, k + 1]
                    )
                    flush_files(files)

                    print(
                        f"[RUN] {scenario_key}: origin={origin}, start={start_t}, disruption_till={disrup_till}"
                    )
                    run_single_scenario(
                        sample_dir=sample_dir,
                        schedule_filename=sched,
                        disrupted_tail=tail,
                        disrupted_origin=origin,
                        disruption_till=disrup_till,
                        max_iterations=args.max_iterations,
                        scenario_key=scenario_key,
                        writers=writers,
                        files=files,
                    )
                    flush_files(files)
                    scenario_count += 1

        if scenario_count == 0:
            print(
                f"[WARN] No scenarios executed. resume_from_scenario={resume_from}, "
                f"last_index_seen={global_scenario_index}. "
                "Adjust resume/start_tail settings."
            )
        else:
            print(
                f"[DONE] Generated dataset for {scenario_count} scenarios at {output_dir}. "
                f"Skipped={skipped_count}, first_run={first_run_key}, "
                f"last_index_seen={global_scenario_index}"
            )
    finally:
        close_files(files)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate or resume CSV dataset for transformer dual-variable prediction."
    )
    parser.add_argument(
        "--sample-dir",
        type=str,
        default=r"Input Files/Sample 2a",
        help="Folder containing schedule and supporting Excel files.",
    )
    parser.add_argument(
        "--dates",
        type=str,
        default="4,6,7,8,12",
        help="Comma-separated Nov dates to process.",
    )
    parser.add_argument(
        "--scenarios-per-aircraft",
        type=int,
        default=5,
        help="Disruption scenarios per aircraft per schedule.",
    )
    parser.add_argument(
        "--end-time",
        type=int,
        default=1620,
        help="Upper bound for disruption_till (minutes).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="Maximum CG iterations per scenario.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for scenario generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=r"Transformer/data/csv_dataset",
        help="Output folder for generated CSV files.",
    )
    parser.add_argument(
        "--resume-from-scenario",
        type=int,
        default=0,
        help="Global 1-based scenario index to start/resume from. Use 0 to rely on auto-detection.",
    )
    parser.add_argument(
        "--auto-detect-next-scenario",
        type=int,
        default=1,
        help="1 to auto-detect next scenario index from existing scenario_manifest.csv.",
    )
    parser.add_argument(
        "--append-output",
        type=int,
        default=1,
        help="Kept for compatibility; resume script always appends (safe mode).",
    )
    parser.add_argument(
        "--start-tail",
        type=str,
        default="",
        help="Optional tail id to restart from (e.g., VTICQ). Overrides resume index.",
    )
    parser.add_argument(
        "--start-date",
        type=int,
        default=0,
        help="Optional Nov date for start-tail match (e.g., 4). 0 means first match across dates.",
    )
    parser.add_argument(
        "--overwrite-tail-output",
        type=int,
        default=0,
        help="1 to delete existing rows for start-tail (scenario_key prefix) before resuming.",
    )
    return parser


if __name__ == "__main__":
    # Jupyter kernels pass extra args (e.g., "-f .../kernel-*.json").
    # parse_known_args keeps CLI behavior while avoiding notebook crashes.
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[INFO] Ignoring unknown args: {unknown}")
    if running_in_notebook():
        print("[INFO] Notebook context detected. Call run(args) manually to execute.")
    else:
        run(args)
