"""Experiment A, "remember, register, return".

The agent keeps, per episode, a memory of where it first saw each kind of thing (water, tree,
stone, coal, iron, diamond, plant); a record, over all of training, of what came of every
interaction ("do" on iron while holding a stone pickaxe -> collect_iron, "do" on diamond without
an iron pickaxe -> nothing, ...); and a compass, drawn into the observation, pointing to the most
"curious" remembered thing: rare across episodes, and not yet tried with the tools it holds now.
From --curio_start on, the learner is also paid for approaching that target and for trying it.

  CompassEnv       wraps one crafter.Env. Used by the training workers AND by every evaluation
                   (final video, spectator, death diagnosis), so the policy always sees the same
                   kind of observation. Holds the episode memory and draws the compass.
  CuriosityTracker lives in the trainer. Keeps the cross-episode statistics (rarity, number of
                   tries, the record of outcomes), turns the wrappers' events into extra reward,
                   writes runs/<run>/curiosity.jsonl and curiosity_state.json.

The memory and the compass read the game's own map and the player's position (Crafter's info),
an observation richer than pixels; the network itself still only sees the 64x64 image, now with
the compass drawn into two inventory slots that are always empty (bottom right).
"""
import collections
import json
import math
import os

import numpy as np

# Things the compass can point to: static, and interacted with by "do". Lava is left out on
# purpose (walking into it is death); table and furnace (crafting stations) belong to experiment B.
TARGETS = ("water", "tree", "stone", "coal", "iron", "diamond", "plant")
MINED = ("stone", "coal", "iron", "diamond")  # what "do" gives depends on the pickaxe held
COLORS = {"water": (40, 90, 255), "tree": (20, 160, 40), "stone": (150, 150, 150),
          "coal": (70, 70, 70), "iron": (230, 140, 60), "diamond": (60, 240, 240),
          "plant": (170, 255, 90)}
ACTIONS = ("noop", "move_left", "move_right", "move_up", "move_down", "do", "sleep",
           "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe",
           "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword",
           "make_iron_sword")
HELD = ("sapling", "wood", "stone", "coal", "iron", "diamond")  # materials, for crafting records
HALF_W, HALF_H = 4, 3      # the agent sees 9 x 7 tiles of the world around itself
SLOT_ROWS = slice(56, 63)  # inventory slots 16 and 17 (always empty in Crafter's 64x64 image)
RETURN_DIST = 6            # "returned": reached a target after having been at least this far away


def pickaxe_tier(inv):
    return 3 if inv["iron_pickaxe"] else 2 if inv["stone_pickaxe"] else 1 if inv["wood_pickaxe"] else 0


def tool_key(cls, inv):
    return pickaxe_tier(inv) if cls in MINED else 0


def try_key(cls, tool):
    return f"{cls}|{tool}"


class CompassEnv:
    """crafter.Env + episode memory + compass. Attribute access falls through to the wrapped env
    (env._player, env._world, env.render, ... keep working, e.g. for the death diagnosis)."""

    def __init__(self, env, stats=None, min_score=0.05):
        self.env = env
        self.min_score = min_score
        self.rarity = {c: 1.0 for c in TARGETS}
        self.tries = {}
        if stats:
            self.set_stats(stats)
        self._names = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    # ---- statistics pushed by the trainer (once per update) ----
    def set_stats(self, stats):
        self.rarity = {c: float(stats.get("rarity", {}).get(c, 1.0)) for c in TARGETS}
        self.tries = dict(stats.get("tries", {}))

    def score(self, cls, inv):
        n = self.tries.get(try_key(cls, tool_key(cls, inv)), 0)
        return self.rarity[cls] / math.sqrt(1 + n)

    # ---- helpers on the wrapped game ----
    def _class_at(self, pos):
        mat, obj = self.env._world[pos]
        if obj is not None:
            return type(obj).__name__.lower()
        return mat

    def _id_names(self):
        if self._names is None:
            names = {v: k for k, v in self.env._world._mat_ids.items()}
            names.update({v: k.__name__.lower() for k, v in self.env._sem_view._obj_ids.items()})
            self._names = names
        return self._names

    # ---- episode memory ----
    def _scan(self, semantic, pos):
        """remember the nearest visible instance of every target class not remembered yet."""
        names = self._id_names()
        x0, x1 = max(0, pos[0] - HALF_W), min(semantic.shape[0], pos[0] + HALF_W + 1)
        y0, y1 = max(0, pos[1] - HALF_H), min(semantic.shape[1], pos[1] + HALF_H + 1)
        win = semantic[x0:x1, y0:y1]
        for sid in np.unique(win):
            cls = names.get(int(sid))
            if cls not in TARGETS:
                continue
            self.seen.add(cls)
            if cls in self.memory:
                continue
            xs, ys = np.nonzero(win == sid)
            d = np.abs(xs + x0 - pos[0]) + np.abs(ys + y0 - pos[1])
            k = int(np.argmin(d))
            self.memory[cls] = (int(xs[k] + x0), int(ys[k] + y0))
            self.first_seen.setdefault(cls, self.t)

    def _validate(self):
        """forget remembered things that are gone (mined, eaten, ...)."""
        for cls, p in list(self.memory.items()):
            if self._class_at(p) != cls:
                del self.memory[cls]

    def _select(self, pos, inv):
        best, best_s = None, 0.0
        for cls in self.memory:
            if try_key(cls, tool_key(cls, inv)) in self.tried_ep:
                continue  # already tried with these tools in this episode
            s = self.score(cls, inv)
            if s > best_s:
                best, best_s = cls, s
        cur = self.target
        if cur in self.memory and try_key(cur, tool_key(cur, inv)) not in self.tried_ep:
            cs = self.score(cur, inv)
            if cs >= self.min_score and best_s <= 1.5 * cs:
                return cur  # sticky: only switch for a clearly more curious target
        return best if best_s >= self.min_score else None

    def _dist(self, pos):
        if self.target is None:
            return None
        tx, ty = self.memory[self.target]
        return abs(tx - pos[0]) + abs(ty - pos[1])

    def _update(self, semantic, pos, inv):
        self._scan(semantic, pos)
        self._validate()
        prev = self.target
        self.target = self._select(pos, inv)
        changed = self.target != prev
        dist = self._dist(pos)
        if self.target is not None:
            if changed:
                self.far[self.target] = dist
            else:
                self.far[self.target] = max(self.far.get(self.target, 0), dist)
            self.target_steps[self.target] = self.target_steps.get(self.target, 0) + 1
            if dist <= 1 and self.far.get(self.target, 0) >= RETURN_DIST:
                self.returns[self.target] = self.returns.get(self.target, 0) + 1
                self.far[self.target] = 0
        return changed, dist

    def _draw(self, obs, pos):
        obs = obs.copy()
        obs[SLOT_ROWS, 49:63] = 0
        if self.target is None:
            return obs
        tx, ty = self.memory[self.target]
        dx, dy = tx - pos[0], ty - pos[1]
        dist = abs(dx) + abs(dy)
        obs[57:62, 50:55] = COLORS[self.target]          # slot 16: which class
        sx, sy = int(np.sign(dx)), int(np.sign(dy))      # slot 17: which way (3 x 3 grid of 2 x 2 cells)
        v = 255 if dist <= 2 else 200 if dist <= 6 else 140
        r, c = 57 + 2 * (sy + 1), 57 + 2 * (sx + 1)
        obs[r:r + 2, c:c + 2] = v
        return obs

    # ---- gym-style interface ----
    def reset(self):
        obs = self.env.reset()
        self.memory, self.seen, self.first_seen = {}, set(), {}
        self.tried_ep, self.tried_out = set(), {}
        self.returns, self.target_steps, self.far = {}, {}, {}
        self.target, self.t = None, 0
        p = self.env._player
        self._update(self.env._sem_view(), tuple(int(v) for v in p.pos), p.inventory)
        return self._draw(obs, tuple(int(v) for v in p.pos))

    def step(self, action):
        p = self.env._player
        name = ACTIONS[int(action)]
        face = tuple(int(v) for v in np.array(p.pos) + np.array(p.facing))
        acted_on = self._class_at(face) if name == "do" else None
        inv0 = dict(p.inventory)
        near = self.env._world.nearby(tuple(p.pos), 1)[0] if name.startswith("make") else ()
        ach0 = dict(p.achievements)
        obs, rew, done, info = self.env.step(int(action))
        self.t += 1
        gained = sorted(k for k, v in info["achievements"].items() if v > ach0.get(k, 0))
        outcome = "+".join(gained) if gained else "nothing"
        event = None
        if name == "do" and acted_on is not None:
            tool = tool_key(acted_on, inv0)
            event = {"kind": "do", "cls": acted_on, "tool": tool,
                     "key": f"do:{acted_on}|pickaxe={pickaxe_tier(inv0)}", "outcome": outcome}
            if acted_on in TARGETS:
                tk = try_key(acted_on, tool)
                self.tried_ep.add(tk)
                self.tried_out.setdefault(tk, outcome)
        elif name.startswith("make") or name.startswith("place"):
            stations = "+".join(s for s in ("table", "furnace") if s in near) or "none"
            held = "+".join(k for k in HELD if inv0.get(k, 0) > 0) or "nothing"
            key = f"{name}|near={stations}|has={held}" if name.startswith("make") else name
            event = {"kind": name.split("_")[0], "key": key, "outcome": outcome}
        pos = tuple(int(v) for v in info["player_pos"])
        changed, dist = self._update(info["semantic"], pos, p.inventory)
        curio = {"event": event, "target": self.target, "dist": dist, "changed": changed}
        if done:
            curio["episode"] = {"length": self.t, "seen": sorted(self.seen),
                                "first_seen": self.first_seen, "tried": self.tried_out,
                                "returns": self.returns, "target_steps": self.target_steps}
        info = dict(info)
        info["curio"] = curio
        return self._draw(obs, pos), rew, done, info


class CuriosityTracker:
    """Trainer side: statistics across episodes, the extra reward, and the logs.

    Extra reward (only while .active, i.e. from --curio_start on):
      approach  F = phi(s') - phi(s), phi = -kappa * min(dist to target, 32) / 32, reset whenever the
                target changes or an episode starts (so it cannot be farmed by switching targets);
      try       try_bonus * rarity(class) / sqrt(1 + tries(class, tools)), the first time in an
                episode the agent does "do" on a target class with the tools it holds.
    The game's reward, the logged reward and the Crafter score are never changed.
    """

    def __init__(self, num_envs, kappa=0.5, try_bonus=1.0, window=200, log_path=None):
        self.kappa, self.try_bonus = kappa, try_bonus
        self.hist = collections.deque(maxlen=window)        # classes seen, per finished episode
        self.tries = collections.Counter()                  # "class|tool" -> times tried (all training)
        self.effects = collections.defaultdict(collections.Counter)  # event key -> outcome -> n
        self.prev_phi = [None] * num_envs
        self.ep_bonus = [0.0] * num_envs
        self.tried = [set() for _ in range(num_envs)]       # "class|tool" tried in the current episode
        self.active = False
        self.total = 0.0
        self.steps = self.steps_with_target = 0
        self.log = open(log_path, "a") if log_path else None
        self.get_step = lambda: 0

    def rarity(self):
        if not self.hist:
            return {c: 1.0 for c in TARGETS}
        n = len(self.hist)
        return {c: 1.0 - sum(c in s for s in self.hist) / n for c in TARGETS}

    def stats(self):
        return {"rarity": self.rarity(), "tries": dict(self.tries)}

    def __call__(self, rews, dones, infos):
        rews = np.array(rews, dtype=np.float32, copy=True)
        rar = self.rarity()
        for i, info in enumerate(infos):
            c = info.get("curio")
            if c is None:
                continue
            self.steps += 1
            self.steps_with_target += c["target"] is not None
            ev = c["event"]
            if ev is not None:
                self.effects[ev["key"]][ev["outcome"]] += 1
            # try bonus: first "do" on a target class with these tools in this episode
            if ev is not None and ev["kind"] == "do" and ev["cls"] in TARGETS:
                tk = try_key(ev["cls"], ev["tool"])
                ep_tried = self.tried[i]
                if tk not in ep_tried:
                    ep_tried.add(tk)
                    if self.active:
                        b = self.try_bonus * rar[ev["cls"]] / math.sqrt(1 + self.tries[tk])
                        rews[i] += b
                        self.ep_bonus[i] += b
                        self.total += b
                self.tries[tk] += 1
            # approach shaping
            phi = -self.kappa * min(c["dist"], 32) / 32 if c["target"] is not None else None
            if self.active and phi is not None and self.prev_phi[i] is not None and not c["changed"]:
                f = phi - self.prev_phi[i]
                rews[i] += f
                self.ep_bonus[i] += f
                self.total += f
            self.prev_phi[i] = phi
            if dones[i]:
                self.prev_phi[i] = None
                ep = c.get("episode")
                if ep is not None:
                    self.hist.append(set(ep["seen"]))
                    if self.log is not None:
                        rec = {"step": int(self.get_step()), "active": self.active,
                               "bonus": round(self.ep_bonus[i], 3), **ep}
                        self.log.write(json.dumps(rec) + "\n")
                self.ep_bonus[i] = 0.0
                self.tried[i] = set()
        return rews

    def epoch_summary(self):
        out = {"active": self.active, "bonus_total": round(self.total, 2),
               "target_frac": round(self.steps_with_target / max(1, self.steps), 3),
               "rarity": {c: round(v, 3) for c, v in self.rarity().items()}}
        self.steps = self.steps_with_target = 0
        return out

    def save(self, path):
        state = {"hist": [sorted(s) for s in self.hist], "tries": dict(self.tries),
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
        self.tries.update(state["tries"])
        for k, v in state["effects"].items():
            self.effects[k].update(v)
        self.total = state.get("total", 0.0)


def load_stats(run_dir):
    """the final statistics of a curiosity run (for evaluation), or None if it is not one."""
    path = os.path.join(run_dir, "curiosity_state.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)["stats"]
