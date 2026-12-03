/* Self-Driving Car AI — simulator + decision engine (pure JavaScript)
 * Faithful port of simulator.py. No dependencies, runs in any browser.
 * Exposes: SDC = { runSimulation, decide, GRID_W, GRID_H, H_ROADS, V_ROADS, LIGHTS }
 */
(function (global) {
  "use strict";

  const GRID_W = 24, GRID_H = 14;
  const H_ROADS = [3, 7, 11];
  const V_ROADS = [4, 11, 18];
  const LIGHTS = { "11,3": 0, "11,7": 3, "4,7": 6, "18,7": 9 };
  const LIGHT_CYCLE = [["green", 6], ["yellow", 2], ["red", 6]];
  const CYCLE_LEN = LIGHT_CYCLE.reduce((s, x) => s + x[1], 0);

  // Small seeded RNG (mulberry32) — same seed always gives the same run.
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function isRoad(x, y) {
    return x >= 0 && x < GRID_W && y >= 0 && y < GRID_H &&
      (H_ROADS.includes(y) || V_ROADS.includes(x));
  }

  function lightState(cell, tick) {
    const key = cell[0] + "," + cell[1];
    if (!(key in LIGHTS)) return null;
    let t = (tick + LIGHTS[key]) % CYCLE_LEN;
    for (const [state, dur] of LIGHT_CYCLE) {
      if (t < dur) return state;
      t -= dur;
    }
    return "red";
  }

  /* ---------------- NAVIGATION: A* ---------------- */
  function astar(start, goal) {
    const h = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
    const key = (c) => c[0] + "," + c[1];
    const open = [[h(start, goal), 0, start]];
    const came = {}, cost = { [key(start)]: 0 };
    while (open.length) {
      open.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const [, g, cur] = open.shift();
      if (cur[0] === goal[0] && cur[1] === goal[1]) {
        const path = [cur]; let c = cur;
        while (key(c) in came) { c = came[key(c)]; path.push(c); }
        return path.reverse();
      }
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nxt = [cur[0] + dx, cur[1] + dy];
        if (!isRoad(nxt[0], nxt[1])) continue;
        const ng = g + 1;
        if (!(key(nxt) in cost) || ng < cost[key(nxt)]) {
          cost[key(nxt)] = ng;
          came[key(nxt)] = cur;
          open.push([ng + h(nxt, goal), ng, nxt]);
        }
      }
    }
    return [start, goal];
  }

  /* ---------------- DECISION ENGINE ---------------- */
  /* Real-world scale: 1 grid cell = 5 m, 1 tick = 0.5 s, so 1 cell/tick = 36 km/h. */
  const CELL_M = 5, KMH = 36;
  const m = (d) => (d * CELL_M) + " m";
  function decide(s) {
    const safe = s.rain ? 3.0 : 2.0;
    const stopDist = s.rain ? 2.5 : 1.5;
    const d = (v) => (v === undefined || v === null ? 99 : v);

    if (s.pedestrian_ahead && d(s.pedestrian_dist) <= safe + 1)
      return ["STOP", "Pedestrian on the crossing " + m(s.pedestrian_dist) +
        " ahead — the car must stop and wait."];
    if (s.light_ahead === "red" && d(s.light_dist) <= stopDist + 1)
      return ["STOP", "Red traffic light " + m(s.light_dist) +
        " ahead — stopping at the line."];
    if (s.vehicle_ahead) {
      const vd = d(s.vehicle_dist);
      if (vd <= stopDist)
        return ["STOP", "Vehicle only " + m(vd) + " ahead — too close, stopping."];
      if (vd <= safe + 1)
        return ["SLOW DOWN", "Vehicle " + m(vd) +
          " ahead — easing off to keep a safe following distance."];
    }
    if (s.light_ahead === "yellow" && d(s.light_dist) <= stopDist + 1)
      return ["SLOW DOWN", "Yellow light " + m(s.light_dist) +
        " ahead — slowing down, it may turn red."];
    if (s.intersection_ahead && d(s.intersection_dist) <= 2.0)
      return ["CAUTION", "Intersection " + m(s.intersection_dist) +
        " ahead — slowing to half speed and checking cross traffic."];
    if ((s.speed || 0) < (s.speed_limit || 1.0) - 0.05)
      return ["ACCELERATE", "Road clear — speeding up towards the " +
        ((s.speed_limit || 1.0) * KMH) + " km/h limit."];
    return ["CRUISE", "Road clear — cruising at the speed limit."];
  }

  /* ---------------- ACTORS ---------------- */
  class OtherCar {
    constructor(loop, speed, startFrac) {
      this.loop = loop;
      this.i = 0;
      const [a, b] = [loop[0], loop[1]];
      this.x = a[0] + (b[0] - a[0]) * startFrac;
      this.y = a[1] + (b[1] - a[1]) * startFrac;
      this.speed = speed;
      this.waiting = false;
    }
    step(tick) {
      const target = this.loop[(this.i + 1) % this.loop.length];
      const here = [Math.round(this.x), Math.round(this.y)];
      if (lightState(here, tick) === "red" && (here[0] + "," + here[1]) in LIGHTS) {
        this.waiting = true; return;
      }
      this.waiting = false;
      const dx = target[0] - this.x, dy = target[1] - this.y;
      const dist = Math.abs(dx) + Math.abs(dy);
      if (dist < 0.05) { this.i = (this.i + 1) % this.loop.length; return; }
      const st = Math.min(this.speed, dist);
      this.x += st * (dx > 0 ? 1 : dx < 0 ? -1 : 0);
      this.y += st * (dy > 0 ? 1 : dy < 0 ? -1 : 0);
    }
  }

  class Pedestrian {
    constructor(x, yFrom, yTo, speed, phase) {
      this.x = x; this.yFrom = yFrom; this.yTo = yTo;
      this.y = yFrom; this.dir = 1; this.speed = speed; this.phase = phase;
    }
    step(tick) {
      if (tick < this.phase) return;
      this.y += this.dir * this.speed;
      if (this.y >= this.yTo) { this.y = this.yTo; this.dir = -1; }
      else if (this.y <= this.yFrom) { this.y = this.yFrom; this.dir = 1; }
    }
  }

  function aheadCells(x, y, heading, n) {
    const out = [];
    for (let i = 0; i < n; i++)
      out.push([Math.round(x + heading[0] * (i + 1)), Math.round(y + heading[1] * (i + 1))]);
    return out;
  }

  /* ---------------- FULL SIMULATION ---------------- */
  function runSimulation(traffic, seed, speedLimit) {
    traffic = traffic || "medium"; seed = seed || 7; speedLimit = speedLimit || 1.0;
    const rand = rng(seed);
    const start = [0, 7], goal = [23, 11];
    const route = astar(start, goal);

    const loops = [
      [[0, 3], [23, 3]], [[0, 11], [23, 11]],
      [[4, 0], [4, 13]], [[18, 13], [18, 0]], [[11, 0], [11, 13]],
    ];
    const nCars = { low: 2, medium: 3, high: 5 }[traffic] || 3;
    const cars = [];
    for (let i = 0; i < nCars; i++)
      cars.push(new OtherCar(loops[i % loops.length],
        Math.round((0.35 + rand() * 0.25) * 100) / 100,
        Math.round(rand() * 0.8 * 100) / 100));
    const nPeds = { low: 1, medium: 2, high: 3 }[traffic] || 2;
    const peds = [
      new Pedestrian(8, 5.5, 8.5, 0.25, 5 + Math.floor(rand() * 15)),
      new Pedestrian(15, 5.5, 8.5, 0.25, 20 + Math.floor(rand() * 20)),
      new Pedestrian(11, 1.5, 4.5, 0.25, 30 + Math.floor(rand() * 25)),
    ].slice(0, nPeds);

    let px = start[0], py = start[1], wp = 1, speed = 0;
    const frames = [], decisions = [];
    let arrived = false;

    for (let tick = 0; tick < 240; tick++) {
      const target = route[Math.min(wp, route.length - 1)];
      const dx = target[0] - px, dy = target[1] - py;
      let heading = [dx > 0.5 ? 1 : dx < -0.5 ? -1 : 0, dy > 0.5 ? 1 : dy < -0.5 ? -1 : 0];
      if (heading[0] === 0 && heading[1] === 0) heading = [1, 0];

      const ahead = aheadCells(px, py, heading, 5);
      let pedA = false, pedD = 99, vehA = false, vehD = 99, lightA = null, lightD = 99,
          intA = false, intD = 99;
      ahead.forEach((cell, j) => {
        for (const p of peds)
          if (Math.round(p.x) === cell[0] && Math.round(p.y) === cell[1]) { pedA = true; pedD = j + 1; }
        for (const c of cars)
          if (Math.round(c.x) === cell[0] && Math.round(c.y) === cell[1]) { vehA = true; vehD = j + 1; }
        const st = lightState(cell, tick);
        if (st !== null && lightA === null) { lightA = st; lightD = j + 1; }
        if ((cell[0] + "," + cell[1]) in LIGHTS && !intA) { intA = true; intD = j + 1; }
      });

      const sensors = {
        pedestrian_ahead: pedA, pedestrian_dist: pedD,
        light_ahead: lightA, light_dist: lightD,
        vehicle_ahead: vehA, vehicle_dist: vehD,
        intersection_ahead: intA, intersection_dist: intD,
        speed: Math.round(speed * 100) / 100, speed_limit: speedLimit,
      };
      const [action, reason] = decide(sensors);

      if (action === "STOP") speed = 0;
      else if (action === "SLOW DOWN") { const t = 0.4; speed = speed < t ? speed + 0.2 : Math.max(t, speed - 0.3); }
      else if (action === "CAUTION") { const t = 0.5; speed = speed < t ? speed + 0.2 : Math.min(t, speed); }
      else if (action === "ACCELERATE") speed = Math.min(speedLimit, speed + 0.2);
      else speed = speedLimit;

      let remaining = speed;
      while (remaining > 0 && wp < route.length) {
        const [tx, ty] = route[wp];
        const step = Math.min(remaining, Math.abs(tx - px) + Math.abs(ty - py));
        if (step <= 0) { wp++; continue; }
        if (Math.abs(tx - px) > 0) px += step * (tx > px ? 1 : -1);
        else py += step * (ty > py ? 1 : -1);
        remaining -= step;
        if (Math.abs(tx - px) < 0.05 && Math.abs(ty - py) < 0.05) { px = tx; py = ty; wp++; }
      }

      cars.forEach((c) => c.step(tick));
      peds.forEach((p) => p.step(tick));

      const lights = {};
      Object.keys(LIGHTS).forEach((k) => {
        const [x, y] = k.split(",").map(Number);
        lights[k] = lightState([x, y], tick);
      });
      frames.push({
        t: tick,
        car: { x: Math.round(px * 100) / 100, y: Math.round(py * 100) / 100,
               heading, speed: Math.round(speed * 100) / 100 },
        cars: cars.map((c) => ({ x: Math.round(c.x * 100) / 100, y: Math.round(c.y * 100) / 100, waiting: c.waiting })),
        pedestrians: peds.map((p) => ({ x: Math.round(p.x * 100) / 100, y: Math.round(p.y * 100) / 100 })),
        lights,
        decision: { action, reason, sensors },
      });
      if (!decisions.length || decisions[decisions.length - 1].action !== action)
        decisions.push({ t: tick, action, reason });

      if (wp >= route.length) {
        arrived = true;
        frames[frames.length - 1].decision = {
          action: "ARRIVED", reason: "Destination reached safely — trip complete.", sensors };
        decisions.push({ t: tick, action: "ARRIVED", reason: "Destination reached safely." });
        break;
      }
    }

    const counts = {};
    decisions.forEach((d) => { counts[d.action] = (counts[d.action] || 0) + 1; });
    return {
      route, start, goal, frames, decisions,
      summary: {
        ticks: frames.length, arrived,
        stops: counts.STOP || 0,
        slow_downs: (counts["SLOW DOWN"] || 0) + (counts.CAUTION || 0),
        decisions_count: decisions.length,
      },
    };
  }

  global.SDC = { runSimulation, decide, GRID_W, GRID_H, H_ROADS, V_ROADS, LIGHTS };
})(typeof window !== "undefined" ? window : globalThis);
