"""Experiment B, "plan by recipe": a tech-tree planner built on what the agent itself recorded.

Experiment A showed that the record of outcomes learns the rules of the world (which pickaxe mines
what, what the iron recipe needs) but that curiosity alone does not use them. Experiment B uses them:

  RecipeBook    learned in the trainer from every interaction (all seeds' envs of one run):
                - mining: the lowest pickaxe that ever worked on a material; if none worked yet,
                  one above the best that failed ("diamond failed with stone -> needs iron");
                - crafting / placing: what was in reach and held at EVERY success (stations that were
                  always near, the smallest amount of each material held). A recipe that never worked
                  yet is a hypothesis: "every station I know + one of every material I ever collected"
                  (the science-tree move: combine everything you have at every station you know).
  PlanEnv       wraps one crafter.Env (training workers AND every evaluation). It picks a goal (the
                rarest tech-tree achievement not yet unlocked in this episode), plans backwards through
                the book to the first missing requirement (a step: collect / goto / place / make /
                explore), remembers where materials and its own stations are, and draws a compass:
                slot 16 = what the step is about (colour), slot 17 = an arrow to it, a "+" for
                "do it here", four corners for "search". A vital at 3 or less comes first (drink / eat).
  PlanTracker   in the trainer: learns the book, pushes it to the workers once per update, pays the
                extra reward from --plan_start on, writes runs/<run>/plan.jsonl and plan_state.json.

Extra reward (only while active): approach F = phi(s') - phi(s), phi = -nav * min(dist, 32) / 32 to the
current step's target (reset when the step changes), and +bonus when the agent completes the step it
was given (at most 20 per episode). The game's reward, the logged reward and the score never change.

Like experiment A, the memory reads the game's map and the player's position (richer than pixels);
the network itself still only sees the 64x64 image with the compass in two always-empty slots.
"""
import collections
import json
import math
import os

import numpy as np

from common.curiosity import ACTIONS, SLOT_ROWS, pickaxe_tier

# the tech tree the planner aims along, shallow to deep (ties in rarity go to the shallower goal)
TECH_ORDER = ("collect_wood", "place_table", "make_wood_pickaxe", "make_wood_sword", "collect_stone",
              "collect_coal", "place_furnace", "make_stone_pickaxe", "make_stone_sword", "collect_iron",
              "make_iron_pickaxe", "make_iron_sword", "collect_diamond")
MATERIALS = ("wood", "stone", "coal", "iron", "diamond")       # what crafting can consume
SOURCE = {"wood": "tree", "stone": "stone", "coal": "coal", "iron": "iron", "diamond": "diamond",
          "drink": "water", "food": "cow"}                       # item -> the class that gives it
MINEABLE = ("tree", "stone", "coal", "iron", "diamond", "water")
STATIONS = ("table", "furnace")
REMEMBER = MINEABLE + STATIONS + ("cow",)
TOOL = {1: "wood_pickaxe", 2: "stone_pickaxe", 3: "iron_pickaxe"}
COLORS = {"tree": (20, 160, 40), "stone": (150, 150, 150), "coal": (70, 70, 70), "iron": (230, 140, 60),
          "diamond": (60, 240, 240), "water": (40, 90, 255), "cow": (240, 240, 240),
          "table": (160, 100, 40), "furnace": (220, 60, 40),
          "wood_pickaxe": (230, 190, 120), "stone_pickaxe": (120, 120, 200), "iron_pickaxe": (255, 200, 120),
          "wood_sword": (200, 140, 60), "stone_sword": (90, 90, 160), "iron_sword": (255, 120, 90)}
RANK = {"make": 0, "place": 0, "collect": 1, "goto": 2, "explore": 3, "none": 4}
GOTO_MAX = 8        # a remembered station farther than this is rebuilt rather than walked back to
LOW_VITAL = 3       # drink / food at or below this comes first
HALF_W, HALF_H = 4, 3


# ----------------------------------------------------------------------------- recipe book
def empty_book():
    return {"mine": {}, "req": {}, "stations": [], "collected": []}


def mine_tier(book, cls):
    return int(book["mine"].get(cls, 0))


def requirements(book, action):
    """(near stations, {material: amount}, learned?) for a make_* / place_* action."""
    r = book["req"].get(action)
    if r and r.get("n", 0) > 0:
        return list(r["near"]), dict(r["has"]), True
    # never worked yet: a hypothesis. Every material ever collected (one more of each than held in any
    # failed attempt: "it failed with what I had, so bring more"), and for crafting every known station.
    hyp = book.get("hyp", {}).get(action, {})
    has = {m: max(1, int(hyp.get(m, 0))) for m in book["collected"] if m in MATERIALS}
    return (list(book["stations"]) if action.startswith("make_") else []), has, False


class RecipeLearner:
    """Trainer side: turns interaction events into the book."""

    def __init__(self):
        self.mine_ok = collections.defaultdict(set)     # class -> pickaxe tiers that worked
        self.mine_fail = collections.defaultdict(set)   # class -> tiers that did nothing
        self.req = {}                                   # action -> {"n", "near", "has"}
        self.fails = collections.Counter()              # action -> failed attempts
        self.fail_max = collections.defaultdict(dict)   # action -> material -> most held in an informative failure
        self.stations, self.collected = set(), set()

    def add(self, ev):
        if ev["kind"] == "do":
            if ev["cls"] in MINEABLE:
                (self.mine_ok if ev["ok"] else self.mine_fail)[ev["cls"]].add(int(ev["tool"]))
                if ev["ok"] and ev["cls"] != "water":
                    self.collected.add({v: k for k, v in SOURCE.items()}.get(ev["cls"], ev["cls"]))
            return
        a = ev["action"]
        if not ev["ok"]:
            self.fails[a] += 1
            # informative failure: a place on a free tile, or a craft with every known station in reach
            if (a.startswith("place_") and ev.get("target_ok")) or \
                    (a.startswith("make_") and set(ev["near"]) >= self.stations):
                fm = self.fail_max[a]
                listed = {m: max(1, fm.get(m, 0)) for m in self.collected if m in MATERIALS}
                if all(int(ev["inv"].get(m, 0)) >= k for m, k in listed.items()):  # had the whole list, still failed
                    for m in MATERIALS:
                        fm[m] = min(8, max(fm.get(m, 0), int(ev["inv"].get(m, 0)) + 1))
            return
        held = {m: int(v) for m, v in ev["inv"].items() if m in MATERIALS and v > 0}
        near = set(ev["near"])
        r = self.req.get(a)
        if r is None:
            self.req[a] = {"n": 1, "near": sorted(near), "has": held}
        else:  # keep only what was present at every success, at the smallest amount seen
            r["n"] += 1
            r["near"] = sorted(set(r["near"]) & near)
            r["has"] = {m: min(k, held[m]) for m, k in r["has"].items() if m in held}
        if a.startswith("place_") and a[6:] in STATIONS:
            self.stations.add(a[6:])

    def book(self):
        mine = {}
        for cls in set(self.mine_ok) | set(self.mine_fail):
            if self.mine_ok[cls]:
                mine[cls] = min(self.mine_ok[cls])
            else:
                mine[cls] = min(3, max(self.mine_fail[cls]) + 1)
        return {"mine": mine, "req": {a: dict(r) for a, r in self.req.items()},
                "stations": sorted(self.stations), "collected": sorted(self.collected),
                "fails": dict(self.fails), "hyp": {a: dict(v) for a, v in self.fail_max.items()}}

    def state(self):
        return {"fail_max": {a: dict(v) for a, v in self.fail_max.items()},
                "mine_ok": {k: sorted(v) for k, v in self.mine_ok.items()},
                "mine_fail": {k: sorted(v) for k, v in self.mine_fail.items()},
                "req": self.req, "fails": dict(self.fails),
                "stations": sorted(self.stations), "collected": sorted(self.collected)}

    def load(self, s):
        for k, v in s["mine_ok"].items():
            self.mine_ok[k].update(v)
        for k, v in s["mine_fail"].items():
            self.mine_fail[k].update(v)
        self.req.update(s["req"])
        for a, v in s.get("fail_max", {}).items():
            self.fail_max[a].update(v)
        self.fails.update(s["fails"])
        self.stations.update(s["stations"])
        self.collected.update(s["collected"])


# ----------------------------------------------------------------------------- planner
def plan_step(goal, inv, near, dist_to, book, stack=()):
    """The first thing to do for `goal`, as (kind, what): kind is collect / goto / place / make /
    explore / none. `near`: stations within reach now; `dist_to(cls)`: distance to the remembered
    nearest instance of a class, or None."""
    if goal in stack or len(stack) > 8:
        return ("none", None)
    stack = stack + (goal,)
    if goal.startswith("collect_"):
        item = goal[8:]
        cls = SOURCE.get(item, item)
        need = mine_tier(book, cls)
        if pickaxe_tier(inv) < need:
            return plan_step(f"make_{TOOL[need]}", inv, near, dist_to, book, stack)
        return ("collect", cls) if dist_to(cls) is not None else ("explore", cls)
    near_req, has, _ = requirements(book, goal)
    need = dict(has)
    station_steps = []
    for s in near_req:
        if s in near:
            continue
        d = dist_to(s)
        if d is not None and d <= GOTO_MAX:
            station_steps.append(("goto", s))
        else:  # build a new one here: its materials join the shopping list
            station_steps.append(("place", s))
            _, place_has, _ = requirements(book, f"place_{s}")
            for m, k in place_has.items():
                need[m] = need.get(m, 0) + k
    options = [plan_step(f"collect_{m}", inv, near, dist_to, book, stack)
               for m in MATERIALS if inv.get(m, 0) < need.get(m, 0)]
    if options:  # do what can be done right here first, then the nearest known thing, then search
        def rank(o):
            d = dist_to(o[1]) if o[0] in ("collect", "goto") else None
            return (RANK[o[0]], d if d is not None else 0)
        return min(options, key=rank)  # (stable: ties keep the materials' order)
    if station_steps:
        kind, s = station_steps[0]
        return (kind, s)
    return ("place", goal[6:]) if goal.startswith("place_") else ("make", goal[5:])


class PlanEnv:
    """crafter.Env + memory of materials and stations + planner + compass. Attribute access falls
    through to the wrapped env (env._player, env._world, env.render, ...)."""

    def __init__(self, env, stats=None):
        self.env = env
        self.book = empty_book()
        self.rarity = {g: 1.0 for g in TECH_ORDER}
        self._names = None
        if stats:
            self.set_stats(stats)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def set_stats(self, stats):
        self.book = stats.get("book", self.book)
        self.rarity = {g: float(stats.get("rarity", {}).get(g, 1.0)) for g in TECH_ORDER}

    # ---- the game ----
    def _class_at(self, pos):
        mat, obj = self.env._world[pos]
        return type(obj).__name__.lower() if obj is not None else mat

    def _ids(self):
        if self._names is None:
            names = {v: k for k, v in self.env._world._mat_ids.items()}
            names.update({v: k.__name__.lower() for k, v in self.env._sem_view._obj_ids.items()})
            self._names = names
        return self._names

    def _near(self, pos):
        mats = self.env._world.nearby(tuple(pos), 1)[0]
        return {s for s in STATIONS if s in mats}

    # ---- memory: nearest known instance of each class ----
    def _scan(self, semantic, pos):
        names = self._ids()
        x0, x1 = max(0, pos[0] - HALF_W), min(semantic.shape[0], pos[0] + HALF_W + 1)
        y0, y1 = max(0, pos[1] - HALF_H), min(semantic.shape[1], pos[1] + HALF_H + 1)
        win = semantic[x0:x1, y0:y1]
        for sid in np.unique(win):
            cls = names.get(int(sid))
            if cls not in REMEMBER:
                continue
            xs, ys = np.nonzero(win == sid)
            d = np.abs(xs + x0 - pos[0]) + np.abs(ys + y0 - pos[1])
            k = int(np.argmin(d))
            p = (int(xs[k] + x0), int(ys[k] + y0))
            old = self.memory.get(cls)
            if old is None or int(d[k]) <= abs(old[0] - pos[0]) + abs(old[1] - pos[1]):
                self.memory[cls] = p
        for cls, p in list(self.memory.items()):  # forget what is gone (mined, eaten, walked away)
            if self._class_at(p) != cls and (cls != "cow" or abs(p[0] - pos[0]) + abs(p[1] - pos[1]) <= 1):
                del self.memory[cls]

    def _dist(self, cls, pos):
        p = self.memory.get(cls)
        return None if p is None else abs(p[0] - pos[0]) + abs(p[1] - pos[1])

    # ---- goal and step ----
    def _pick_goal(self, ach):
        todo = [g for g in TECH_ORDER if ach.get(g, 0) == 0]
        if not todo:
            return None
        best = max(self.rarity[g] for g in todo)
        return next(g for g in todo if self.rarity[g] >= best - 0.02)

    def _plan(self, pos, inv, ach):
        if self.goal is None or ach.get(self.goal, 0) > 0 or self.t - self.goal_t >= 25:
            new = self._pick_goal(ach)
            if new != self.goal:
                self.goals.append(new)
            self.goal, self.goal_t = new, self.t
        near = self._near(pos)
        if inv["drink"] <= LOW_VITAL and self._dist("water", pos) is not None:
            return ("collect", "water"), near
        if inv["food"] <= LOW_VITAL and self._dist("cow", pos) is not None:
            return ("collect", "cow"), near
        if self.goal is None:
            return ("none", None), near
        return plan_step(self.goal, inv, near, lambda c: self._dist(c, pos), self.book), near

    def _target(self, step):
        kind, what = step
        return what if kind in ("collect", "goto") else None

    def _done(self, step, inv0, inv1, ach0, ach1, near1, seen_new):
        kind, what = step
        if kind == "collect":
            item = {v: k for k, v in SOURCE.items()}.get(what, what)
            return inv1.get(item, 0) > inv0.get(item, 0)
        if kind == "goto":
            return what in near1
        if kind in ("place", "make"):
            name = f"{kind}_{what}"
            return ach1.get(name, 0) > ach0.get(name, 0)
        if kind == "explore":
            return what in seen_new
        return False

    def _draw(self, obs, pos):
        obs = obs.copy()
        obs[SLOT_ROWS, 49:63] = 0
        kind, what = self.step_cur
        if kind == "none" or what is None:
            return obs
        obs[57:62, 50:55] = COLORS.get(what, (255, 255, 255))
        if kind in ("collect", "goto"):
            tx, ty = self.memory[what]
            dx, dy = tx - pos[0], ty - pos[1]
            d = abs(dx) + abs(dy)
            sx, sy = (0, 0) if d <= 1 else (int(np.sign(dx)), int(np.sign(dy)))
            if d == 1:  # adjacent: show which side to face
                sx, sy = int(np.sign(dx)), int(np.sign(dy))
            r, c = 57 + 2 * (sy + 1), 57 + 2 * (sx + 1)
            obs[r:r + 2, c:c + 2] = 255 if d <= 2 else 200 if d <= 6 else 140
        elif kind in ("place", "make"):   # "+": do it here
            for r, c in ((59, 59), (57, 59), (61, 59), (59, 57), (59, 61)):
                obs[r:r + 2, c:c + 2] = 255
        elif kind == "explore":           # four corners: search for it
            for r, c in ((57, 57), (57, 61), (61, 57), (61, 61)):
                obs[r:r + 2, c:c + 2] = 255
        return obs

    # ---- gym-style interface ----
    def reset(self):
        obs = self.env.reset()
        p = self.env._player
        self.memory, self.t = {}, 0
        self.goal, self.goal_t, self.goals = None, 0, []
        self.completed, self.step_steps = [], collections.Counter()
        self.iron_held = self.iron_ready = 0
        self.make_ready = self.make_other = 0
        pos = tuple(int(v) for v in p.pos)
        self._scan(self.env._sem_view(), pos)
        self.step_cur, _ = self._plan(pos, p.inventory, p.achievements)
        return self._draw(obs, pos)

    def step(self, action):
        p = self.env._player
        name = ACTIONS[int(action)]
        pos0 = tuple(int(v) for v in p.pos)
        face = (pos0[0] + int(p.facing[0]), pos0[1] + int(p.facing[1]))
        acted_on = self._class_at(face) if name == "do" else None
        inv0, ach0 = dict(p.inventory), dict(p.achievements)
        near0 = self._near(pos0)
        step0, seen0 = self.step_cur, set(self.memory)
        obs, rew, done, info = self.env.step(int(action))
        self.t += 1
        inv1, ach1 = info["inventory"], info["achievements"]
        gained = sorted(k for k, v in ach1.items() if v > ach0.get(k, 0))
        event = None
        if name == "do" and acted_on is not None:
            item = {v: k for k, v in SOURCE.items()}.get(acted_on, acted_on)
            event = {"kind": "do", "cls": acted_on, "tool": pickaxe_tier(inv0),
                     "ok": inv1.get(item, 0) > inv0.get(item, 0),
                     "key": f"do:{acted_on}|pickaxe={pickaxe_tier(inv0)}",
                     "outcome": "+".join(gained) or "nothing"}
        elif name.startswith("make") or name.startswith("place"):
            ok = ach1.get(name, 0) > ach0.get(name, 0)
            fmat, fobj = self.env._world[face]
            target_ok = fmat in ("grass", "sand", "path") and fobj is None
            held = {m: int(inv0.get(m, 0)) for m in MATERIALS + ("sapling",) if inv0.get(m, 0) > 0}
            stations = "+".join(sorted(near0)) or "none"
            event = {"kind": name.split("_")[0], "action": name, "ok": ok, "near": sorted(near0), "inv": held,
                     "target_ok": target_ok,
                     "key": f"{name}|near={stations}|has=" + ("+".join(held) or "nothing"),
                     "outcome": "+".join(gained) or "nothing"}
            if name.startswith("make"):
                if step0 == ("make", name[5:]):
                    self.make_ready += 1
                else:
                    self.make_other += 1
        pos = tuple(int(v) for v in info["player_pos"])
        self._scan(info["semantic"], pos)
        near1 = self._near(pos)
        completed = self._done(step0, inv0, inv1, ach0, ach1, near1, set(self.memory) - seen0)
        label0 = f"{step0[0]}:{step0[1]}"
        if completed:
            self.completed.append(label0)
        self.step_steps[label0] += 1
        if inv1.get("iron", 0) > 0:
            self.iron_held += 1
            self.iron_ready += near1 >= {"table", "furnace"}
        self.step_cur, _ = self._plan(pos, inv1, ach1)
        tgt = self._target(self.step_cur)
        dist = self._dist(tgt, pos) if tgt is not None else None
        curio = {"event": event, "step": f"{self.step_cur[0]}:{self.step_cur[1]}", "target": tgt,
                 "dist": dist, "changed": self.step_cur != step0, "completed": label0 if completed else None,
                 "goal": self.goal}
        if done:
            curio["episode"] = {"length": self.t, "goals": self.goals, "completed": self.completed[:200],
                                "step_steps": dict(self.step_steps.most_common(30)),
                                "iron_held": self.iron_held, "iron_ready": self.iron_ready,
                                "make_ready": self.make_ready, "make_other": self.make_other,
                                "achievements": sorted(k for k, v in ach1.items() if v > 0)}
        info = dict(info)
        info["curio"] = curio
        return self._draw(obs, pos), rew, done, info


class PlanTracker:
    """Trainer side of experiment B (see the module docstring)."""

    def __init__(self, num_envs, nav=0.5, bonus=0.25, max_bonus=20, window=200, log_path=None):
        self.nav, self.bonus, self.max_bonus = nav, bonus, max_bonus
        self.learner = RecipeLearner()
        self.hist = collections.deque(maxlen=window)        # achievements unlocked, per finished episode
        self.effects = collections.defaultdict(collections.Counter)
        self.prev_phi = [None] * num_envs
        self.n_bonus = [0] * num_envs
        self.ep_extra = [0.0] * num_envs
        self.active = False
        self.total = 0.0
        self.counts = collections.Counter()
        self.log = open(log_path, "a") if log_path else None
        self.get_step = lambda: 0

    def rarity(self):
        if not self.hist:
            return {g: 1.0 for g in TECH_ORDER}
        n = len(self.hist)
        return {g: 1.0 - sum(g in s for s in self.hist) / n for g in TECH_ORDER}

    def stats(self):
        return {"book": self.learner.book(), "rarity": self.rarity()}

    def __call__(self, rews, dones, infos):
        rews = np.array(rews, dtype=np.float32, copy=True)
        for i, info in enumerate(infos):
            c = info.get("curio")
            if c is None:
                continue
            self.counts["steps"] += 1
            self.counts["step:" + c["step"].split(":")[0]] += 1
            ev = c["event"]
            if ev is not None:
                self.effects[ev["key"]][ev["outcome"]] += 1
                self.learner.add(ev)
            if c["completed"]:
                self.counts["completed"] += 1
                if self.active and self.n_bonus[i] < self.max_bonus:
                    rews[i] += self.bonus
                    self.ep_extra[i] += self.bonus
                    self.total += self.bonus
                    self.n_bonus[i] += 1
            phi = -self.nav * min(c["dist"], 32) / 32 if c["dist"] is not None else None
            if self.active and phi is not None and self.prev_phi[i] is not None and not c["changed"]:
                f = phi - self.prev_phi[i]
                rews[i] += f
                self.ep_extra[i] += f
                self.total += f
            self.prev_phi[i] = phi
            if dones[i]:
                self.prev_phi[i] = None
                ep = c.get("episode")
                if ep is not None:
                    self.hist.append(set(ep["achievements"]))
                    self.counts["iron_held"] += ep["iron_held"]
                    self.counts["iron_ready"] += ep["iron_ready"]
                    if self.log is not None:
                        rec = {"step": int(self.get_step()), "active": self.active,
                               "extra": round(self.ep_extra[i], 3), **ep}
                        self.log.write(json.dumps(rec) + "\n")
                self.ep_extra[i] = 0.0
                self.n_bonus[i] = 0
        return rews

    def epoch_summary(self):
        n = max(1, self.counts["steps"])
        out = {"active": self.active, "extra_total": round(self.total, 2),
               "completed_per_k": round(1000 * self.counts["completed"] / n, 2),
               "iron_ready_share": round(self.counts["iron_ready"] / max(1, self.counts["iron_held"]), 4),
               "steps": {k[5:]: round(v / n, 3) for k, v in self.counts.items() if k.startswith("step:")},
               "mine": self.learner.book()["mine"]}
        self.counts = collections.Counter()
        return out

    def save(self, path):
        state = {"hist": [sorted(s) for s in self.hist], "learner": self.learner.state(),
                 "effects": {k: dict(v) for k, v in self.effects.items()}, "total": self.total,
                 "stats": self.stats()}
        with open(path + ".tmp", "w") as f:
            json.dump(state, f, indent=1, sort_keys=True)
        os.replace(path + ".tmp", path)
        if self.log is not None:
            self.log.flush()

    def load(self, path):
        with open(path) as f:
            state = json.load(f)
        self.hist.extend(set(s) for s in state["hist"])
        self.learner.load(state["learner"])
        for k, v in state["effects"].items():
            self.effects[k].update(v)
        self.total = state.get("total", 0.0)


def eval_wrapper(run_dir):
    """env -> wrapped env, for evaluating a run exactly as it was trained (experiment A or B);
    None for a plain run."""
    path = os.path.join(run_dir, "config.json")
    args = json.load(open(path)).get("args", {}) if os.path.isfile(path) else {}
    if args.get("plan"):
        st = os.path.join(run_dir, "plan_state.json")
        stats = json.load(open(st))["stats"] if os.path.isfile(st) else {}
        return lambda e: PlanEnv(e, stats)
    if args.get("curiosity"):
        from common.curiosity import CompassEnv, load_stats
        stats = load_stats(run_dir) or {}
        return lambda e: CompassEnv(e, stats)
    return None
