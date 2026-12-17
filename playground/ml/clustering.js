const clustering = (() => {
  const lessons = [
    [
      "Labels",
      "What if nobody gives us the answers?",
      "A shop has 90 days of receipts. In BudgetCheck, we learned from a known answer for each home. That was <b>supervised learning</b>. Here we could train a model to predict a return visit if past examples include that answer.",
      "What if we only have orders and spending? We can look for groups of shoppers with similar habits. Learning structure without a target column is <b>unsupervised learning</b>. Each group is a <b>cluster</b>.",
      "Switch the business question. Watch which column appears. Could you check a predicted Yes or No using the second table?",
      "One shop · two questions",
      "Compare inputs and answers",
    ],
    [
      "Group",
      "Can you group six shoppers?",
      "Each dot is a shopper. Read the number of orders across and the total spent up. For example, B placed two orders and spent PKR 3,000. Nearby dots represent similar shopping habits on these axes.",
      "For now we count spending in thousands of rupees. You can group by eye with six shoppers. For thousands of customers we need a repeatable rule.",
      "Select the three dots you would put together. Use the buttons or tap the plot. Can you make two tight groups?",
      "Group by eye · choose three",
      "Store two features per shopper",
    ],
    [
      "Start",
      "What does K-Means mean?",
      "<b>K</b> is the number of groups we ask for. A <b>mean</b> is an average. For K = 2 we start with two tentative centres, called <b>centroids</b>. Each centre will become the average location of its group.",
      "We need somewhere to start before we know the groups. Try placing two centres on existing shoppers. A poor starting pair can need extra rounds or produce a different final answer.",
      "Choose two shoppers as starting centres. Try A and C first. They start close together. The next step uses your choices.",
      "Step 1 · place two centres",
      "Choose starting points",
    ],
    [
      "Assign",
      "Which centre is closer?",
      "Compare each shopper with both centres using the straight-line distance from the Vector Playground. Square the two gaps, add the squares, then take the square root.",
      "Give each shopper to its closest centre. We call this <b>assignment</b>. If distances tie in this exercise, the first centre wins. These group numbers are temporary names.",
      "Choose a shopper and predict its group. Check the distances, then reveal all six assignments. The centres stay put during this step.",
      "Step 2 · assign each shopper",
      "Calculate both distances",
    ],
    [
      "Move",
      "How do the centres move?",
      "Keep the groups fixed for a moment. Average the order counts in each group. Separately average the spending values. The two averages give the new centre. A centre can sit between actual shoppers.",
      "Next, assign each shopper to the closest updated centre. Repeat these two steps until the assignments stop changing. This is called <b>convergence</b>. It means this run has settled. Another start may find different groups.",
      "Alternate Move centres and Reassign. Watch for dots that change groups. Select either group to see its arithmetic. Try a different start using Back.",
      "Step 3 · move and repeat",
      "Average one group",
    ],
    [
      "Scale",
      "Can rupees hide shopping habits?",
      "Now compare twelve shoppers. Two people can spend the same total even if one visits once and the other visits often. We want both clues to count.",
      "K-Means uses distances. A PKR 1,000 gap can overwhelm a gap of eight orders. Chapter 7’s <b>standardization</b> subtracts each column’s mean and divides by its standard deviation. Now each gap is measured in units of spread.",
      "Keep K at 3. Switch between rupees, thousands of rupees and standardized values. Compare shoppers I and J. The plot keeps the same axes while the distance calculation changes.",
      "Same shoppers · different units",
      "Scale both columns",
    ],
    [
      "Elbow",
      "How many groups should we try?",
      "Six shoppers looked like two groups. With more data, K is a choice. One clue is <b>inertia</b>. Square each shopper’s distance to its own centre and add those numbers. Small totals mean tight groups.",
      "More centres usually reduce this total. With one centre per shopper it would be zero, but we would learn little. Look for an <b>elbow</b>, where the next group buys much less improvement.",
      "Compare K = 1 through 6 on the same standardized data. Find the bend. There may be several reasonable answers, or no obvious bend.",
      "Choose K · look for a bend",
      "Measure the next improvement",
    ],
    [
      "Check",
      "Are the groups well separated?",
      "The <b>silhouette score</b> checks whether shoppers are closer to their own group than to the nearest other group. Compare average distances to people, not distances to the centres.",
      "Near +1 means a good separation. Near zero means the shopper is on a boundary. A negative value means another group is closer on average. We average the shopper scores to compare choices of K.",
      "Choose K, then select a shopper. Compare its score with the average across all shoppers. Does the strongest average agree with the elbow?",
      "Check K · silhouette scores",
      "Calculate one silhouette",
    ],
    [
      "ShopperIQ",
      "What would you call each group?",
      "The group numbers are labels we can name. We make them useful by inspecting the original units. A group with many small visits might deserve a different experiment from one with a few large purchases.",
      "Use K as a working choice. Look at the elbow, silhouette, group sizes and whether each profile suggests a distinct action. A wholesale order or unusual purchase could shift a centre.",
      "Compare two, three and four groups. Pick a group and describe its shopping pattern. In ShopperIQ you’ll add a third clue, days since the last order.",
      "ShopperIQ · describe a segment",
      "Summarize a group",
    ],
  ];
  const six = [
    [1, 1],
    [2, 3],
    [3, 2],
    [7, 7],
    [8, 9],
    [9, 8],
  ];
  const dozen = [...six, [1, 3], [2, 8], [1, 7], [9, 7], [3, 9], [2, 10]];
  const ids = "ABCDEFGHIJKL";
  const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const centre = (rows) => [0, 1].map((j) => avg(rows.map((p) => p[j])));
  const sq = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
  const distance = (p, q) => Math.sqrt(sq(p, q));
  function assign(data, centres) {
    return data.map((p) => {
      const d = centres.map((q) => sq(p, q));
      return d.indexOf(Math.min(...d));
    });
  }
  const members = (data, groups, j) => data.filter((p, i) => groups[i] === j);
  const same = (a, b) => a.every((x, i) => x === b[i]);
  function silhouette(data, groups, i) {
    const own = groups[i],
      a = [],
      other = new Map();
    data.forEach((p, j) => {
      if (i === j) return;
      if (groups[j] === own) a.push(distance(data[i], p));
      else {
        if (!other.has(groups[j])) other.set(groups[j], []);
        other.get(groups[j]).push(distance(data[i], p));
      }
    });
    if (!other.size) return null;
    const b = Math.min(...[...other.values()].map(avg));
    return a.length
      ? { a: avg(a), b, s: (b - avg(a)) / Math.max(avg(a), b) }
      : { a: null, b, s: 0 };
  }
  // All possible starting subsets are small enough for twelve points.
  const cache = new Map();
  function fit(k, mode = 2) {
    const key = k + "-" + mode;
    if (cache.has(key)) return cache.get(key);
    const means = centre(dozen),
      sd = means.map((m, j) =>
        Math.sqrt(avg(dozen.map((row) => (row[j] - m) ** 2))),
      );
    const data = dozen.map((row) =>
      mode === 2
        ? row.map((x, j) => (x - means[j]) / sd[j])
        : [row[0], row[1] * (mode === 0 ? 1000 : 1)],
    );
    let best;
    function visit(seeds, next) {
      if (seeds.length < k) {
        for (let i = next; i <= data.length - k + seeds.length; i++)
          visit([...seeds, data[i]], i + 1);
        return;
      }
      let groups = assign(data, seeds);
      for (let iter = 0; iter < 50; iter++) {
        const bins = seeds.map((_, j) => members(data, groups, j));
        if (bins.some((bin) => !bin.length)) return;
        const centres = bins.map(centre),
          updated = assign(data, centres);
        if (same(groups, updated)) {
          const inertia = data.reduce(
            (sum, p, i) => sum + sq(p, centres[groups[i]]),
            0,
          );
          if (!best || inertia < best.inertia - 1e-9)
            best = {
              groups,
              inertia,
              centres: bins.map((_, j) => centre(members(dozen, groups, j))),
            };
          return;
        }
        groups = updated;
      }
    }
    visit([], 0);
    best.details = data.map((_, i) => silhouette(data, best.groups, i));
    best.score = k > 1 ? avg(best.details.map((d) => d.s)) : null;
    cache.set(key, best);
    return best;
  }
  const colors = [
    "var(--violet)",
    "var(--green)",
    "var(--orange)",
    "#287bc4",
    "#be548e",
    "#af8521",
  ];
  const fmt = (n) => Number(n.toFixed(3));
  const pair = (p) => "[" + p.map(fmt).join(", ") + "]";
  function chart(
    data,
    groups = [],
    centres = [],
    focus = -1,
    lines = false,
    selectable = false,
  ) {
    const X = (x) => 53 + x * 29,
      Y = (y) => 318 - y * 29;
    let svg =
      '<svg class="clusterPlot" viewBox="0 0 386 370" role="img" aria-label="Orders across and spend in thousands of PKR up"><text x="14" y="15">Spend · PKR thousands</text>';
    for (let j = 0; j <= 10; j += 2) {
      svg += `<path d="M53 ${Y(j)}H362 M${X(j)} 28V318" stroke="var(--edge)"/><text x="32" y="${Y(j) + 5}" text-anchor="end">${j}</text><text x="${X(j)}" y="340" text-anchor="middle">${j}</text>`;
    }
    if (lines)
      data.forEach((p, i) => {
        const c = centres[groups[i]];
        if (c)
          svg += `<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(c[0])}" y2="${Y(c[1])}" stroke="${colors[groups[i]]}" stroke-width="2" stroke-dasharray="4 3"/>`;
      });
    data.forEach(([x, y], i) => {
      const color = colors[groups[i]] || "var(--sub)";
      svg += `<g transform="translate(${X(x)},${Y(y)})" ${selectable ? 'data-dot="' + i + '" style="cursor:pointer"' : ""}><title>${ids[i]} · ${x} orders · PKR ${y * 1000}</title>${focus === i ? '<circle r="14" fill="none" stroke="var(--ink)" stroke-width="2"/>' : ""}<circle r="10.5" fill="${color}"/><text y="5" text-anchor="middle" fill="var(--paper)" font-weight="bold">${ids[i]}</text></g>`;
    });
    centres.forEach(
      ([x, y], j) =>
        (svg += `<circle cx="${X(x)}" cy="${Y(y)}" r="14" stroke="${colors[j]}" stroke-width="3" fill="none" pointer-events="none" stroke-dasharray="8 3"/>`),
    );
    svg +=
      '<text x="198" y="365" text-anchor="middle">Orders in 90 days</text></svg>';
    return (
      svg +
      (centres.length
        ? '<div class="legend">Dashed rings = centres [orders, PKR thousands] · ' +
          centres
            .map(
              (p, i) =>
                `<b style="color:${colors[i]}">G${i + 1} ${pair(p)}</b>`,
            )
            .join("　") +
          "</div>"
        : "")
    );
  }
  function graph(k) {
    const vals = Array.from({ length: 6 }, (_, i) => fit(i + 1).inertia);
    const x = (i) => 55 + i * 72,
      y = (v) => 217 - (178 * v) / vals[0];
    return `<svg class="clusterPlot" viewBox="0 0 460 270" role="img" aria-label="Inertia by number of clusters"><text x="14" y="16">Inertia · lower means tighter</text>${[0, 8, 16, 24].map((v) => `<path d="M50 ${y(v)}H430" stroke="var(--edge)"/><text x="38" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join("")}<polyline stroke="var(--violet)" stroke-width="3" fill="none" points="${vals.map((v, i) => x(i) + "," + y(v)).join(" ")}"/>${vals.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="${i === k - 1 ? 9 : 5}" fill="${i === k - 1 ? "var(--orange)" : "var(--violet)"}"/><text text-anchor="middle" x="${x(i)}" y="241">${i + 1}</text>`).join("")}<text x="235" text-anchor="middle" y="265">K · number of groups</text></svg>`;
  }
  function choice(id, items, selected) {
    return (
      '<div class="row clusterButtons" id="' +
      id +
      '">' +
      items
        .map(
          (t, j) =>
            `<button aria-pressed="${selected.includes(j)}" class="${selected.includes(j) ? "active" : ""}">${t}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  let seeds = [0, 2],
    chosenK = 3;
  function open(n, reset) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    if (reset || n === 2) seeds = [0, 2];
    if (reset || n === 6) chosenK = 3;
    let manual = [],
      pick = n === 3 || n === 4 ? 1 : 0,
      show = false,
      mode = 0,
      phase = 0,
      round = 0,
      done = false,
      changed = [];
    let centres = seeds.map((i) => six[i]),
      groups = assign(six, centres);
    if (n === 4)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Why move to the average?</summary><p>Imagine two shoppers at 2 and 6 orders. Put a centre at 2. Their squared gaps add to 0² + 4² = 16. At the average, 4, they add to 2² + 2² = 8. For a fixed group, the mean gives the smallest total squared distance.</p></details>",
      );
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Where does the total come from?</summary><p>A shopper 2 units from its centre contributes 2² = 4. Another 3 units away contributes 3² = 9. Together they add 13. The graph uses all twelve shoppers in standardized units. We try every starting subset of shopper positions for each K and keep the lowest total found.</p></details>",
      );
    if (n === 7)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Work out a score by hand</summary><p>Suppose the average distance to others in your group is 1. The average distances to the other two groups are 4 and 7. Take the smaller, 4. Subtract 1 and divide by the larger of 1 and 4. The result is (4 − 1) ÷ 4 = 0.75.</p><p>K = 1 has no other group for comparison. A shopper alone in a group gets a score of zero by convention. Silhouette can favour compact groups, so inspect the profiles too.</p></details>",
      );
    if (n === 8)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day2/08_kmeans/README.md">Open ShopperIQ lab ↗</a>',
      );
    function draw() {
      if (n === 0) {
        v.innerHTML = table(
          ["Shopper", "Orders", "PKR", ...(mode ? [] : ["Returned?"])],
          six
            .slice(0, 4)
            .map(([x, y], j) => [
              ids[j],
              x,
              y * 1000,
              ...(mode ? [] : [["Yes", "No", "No", "Yes"][j]]),
            ]),
        );
        c.innerHTML = choice(
          "task",
          ["Predict return", "Discover groups"],
          [mode],
        );
        o.innerHTML = mode
          ? "<b>Unsupervised.</b> No return labels. Groups summarize similar shopping patterns. We need actual return records to judge a return prediction."
          : "<b>Supervised.</b> The last column records whether each customer returned in the next month. We have answers to learn from.";
        code.textContent = `# Orders and total PKR during the first 90 days
X = [[1, 1000], [2, 3000], [3, 2000], [7, 7000]]
${mode ? "# Clustering uses X alone.\nprint(X)" : "# Later returns are the labels.\ny = [1, 0, 0, 1]\nprint(list(zip(X, y)))"}`;
      }
      if (n === 1) {
        const labels = six.map((_, j) =>
          manual.includes(j) ? 0 : manual.length === 3 ? 1 : -1,
        );
        v.innerHTML = chart(six, labels, [], -1, false, true);
        c.innerHTML =
          choice("manual", [...ids.slice(0, 6)], manual) +
          '<button id="clearGroup">Clear selection</button>';
        o.innerHTML =
          manual.length === 3
            ? `Group 1 · ${manual.map((j) => ids[j]).join(", ")}. Group 2 · ${[...ids.slice(0, 6)].filter((_, j) => !manual.includes(j)).join(", ")}. ${manual.every((j) => j < 3 === manual[0] < 3) ? "You found two tight groups. How could a computer find them?" : "Your group spans both corners. Try putting nearby dots together."}`
            : `Selected ${manual.length} of 3. Choose any three neighbours.`;
        code.textContent = `# Spending is in thousands of PKR.
shoppers = ${JSON.stringify(six)}
print(shoppers[1])  # B`;
      }
      if (n === 2) {
        centres = seeds.map((j) => six[j]);
        v.innerHTML = chart(six, [], centres, -1, false, true);
        c.innerHTML =
          choice("starter", [...ids.slice(0, 6)], seeds) +
          choice("preset", ["Close start · A + C", "Far start · A + F"], []);
        o.innerHTML = `<b>G1 starts at ${ids[seeds[0]]}. G2 starts at ${ids[seeds[1]]}.</b> Choose a new dot to replace the oldest centre. Each dashed ring marks a starting guess.`;
        code.textContent = `# The two starting coordinates
centres = ${JSON.stringify(centres)}
print(centres)`;
      }
      if (n === 3) {
        const p = six[pick],
          dist = centres.map((q) => distance(p, q));
        v.innerHTML = chart(six, show ? groups : [], centres, pick, show, true);
        c.innerHTML =
          choice("shopper", [...ids.slice(0, 6)], [pick]) +
          choice("guess", ["Guess G1", "Guess G2", "Reveal all"], []);
        o.innerHTML = `<b>${ids[pick]} = ${pair(p)}</b><br>${centres.map((q, j) => `G${j + 1} · √((${p[0]} − ${q[0]})² + (${p[1]} − ${q[1]})²) ≈ ${fmt(dist[j])}`).join("<br>")}<br>${show ? (mode === 2 ? "" : mode === groups[pick] ? "Correct. " : "Compare the smaller distance. ") + ids[pick] + " joins G" + (groups[pick] + 1) + "." : "Which is closer?"}`;
        code.textContent = `from math import dist
shopper = ${JSON.stringify(p)}
centres = ${JSON.stringify(centres)}
# dist uses the straight-line distance.
print([dist(shopper, c) for c in centres])`;
      }
      if (n === 4) {
        const rows = members(six, groups, pick),
          next = centre(rows);
        v.innerHTML = chart(six, groups, centres, -1, true);
        c.innerHTML =
          choice("inspect", ["Inspect G1", "Inspect G2"], [pick]) +
          `<div class="row"><button id="advance" class="primary" ${done ? "disabled" : ""}>${done ? "Settled" : phase ? "Reassign shoppers" : "Move centres"}</button><button id="restart">Restart</button></div>`;
        o.innerHTML = `<b>Round ${round + 1} · G${pick + 1} mean</b><br>${["Orders", "Spend (thousands)"].map((name, j) => name + " · (" + rows.map((r) => r[j]).join(" + ") + ") ÷ " + rows.length + " = " + fmt(next[j])).join("<br>")}<br>${done ? "No shopper changed groups. The centres are settled." : phase ? "Centres moved. Check each shopper again." : changed.length ? "Changed groups · " + changed.join(", ") + ". Update the means." : "Start with the assignments from the last step."}`;
        code.textContent = `from statistics import mean
group = ${JSON.stringify(rows)}
# Average each column separately.
print(mean(p[0] for p in group))
print(mean(p[1] for p in group))`;
      }
      if (n === 5) {
        const model = fit(3, mode);
        v.innerHTML = chart(dozen, model.groups, model.centres);
        c.innerHTML = choice(
          "scale",
          ["PKR", "Thousands", "Standardize"],
          [mode],
        );
        const together = model.groups[8] === model.groups[9];
        o.innerHTML = `<b>I and J are ${together ? "together" : "apart"}.</b> Both spent PKR 7,000. I placed ${dozen[8][0]} order and J placed ${dozen[9][0]}. ${mode === 0 ? "In raw rupees, differences in spend dominate." : mode === 1 ? "Changing a unit can change the result, even on the same receipts." : "Both columns now have a standard deviation of one. Distances use the scaled values."}`;
        code.textContent = `from statistics import mean, pstdev
rows = ${JSON.stringify(dozen)}
# Convert the plot's thousands to rupees.
orders = [x for x, y in rows]
spend = [1000*y for x, y in rows]
${mode === 2 ? "def scale(xs):\n    return [(x-mean(xs))/pstdev(xs) for x in xs]\nprint(list(zip(scale(orders), scale(spend))))" : mode === 1 ? "print(list(zip(orders, [x/1000 for x in spend])))" : "print(list(zip(orders, spend)))"}`;
      }
      if (n === 6) {
        const k = chosenK,
          model = fit(k),
          prev = k > 1 ? fit(k - 1).inertia : null;
        v.innerHTML = graph(k);
        c.innerHTML = choice(
          "number",
          [1, 2, 3, 4, 5, 6].map((j) => "K " + j),
          [k - 1],
        );
        o.innerHTML = `<b>K = ${k} · inertia ${fmt(model.inertia)}</b><br>${prev === null ? "One shared centre for all twelve shoppers." : `Improvement from K = ${k - 1} · ${fmt(prev)} − ${fmt(model.inertia)} ≈ ${fmt(prev - model.inertia)}.`} ${k < 6 ? "One more group reduces it by " + fmt(model.inertia - fit(k + 1).inertia) + "." : ""}`;
        code.textContent = `# Compare squared distance totals at a fixed scale.
inertia = ${JSON.stringify([1, 2, 3, 4, 5, 6].map((j) => fmt(fit(j).inertia)))}
k = ${k}
print(inertia[k-1])
if k < len(inertia):
    print(inertia[k-1] - inertia[k])`;
      }
      if (n === 7) {
        chosenK = Math.max(2, chosenK);
        const result = fit(chosenK),
          detail = result.details[pick];
        v.innerHTML = chart(
          dozen,
          result.groups,
          result.centres,
          pick,
          false,
          true,
        );
        c.innerHTML =
          choice(
            "quality",
            [2, 3, 4, 5, 6].map((k) => "K " + k),
            [chosenK - 2],
          ) +
          '<label>Shopper <select id="person">' +
          [...ids]
            .map(
              (t, j) =>
                "<option " +
                (j === pick ? "selected" : "") +
                ">" +
                t +
                "</option>",
            )
            .join("") +
          "</select></label>";
        $("person").onchange = (e) => {
          pick = e.target.selectedIndex;
          draw();
          $("person").focus({ preventScroll: true });
        };
        o.innerHTML = `<b>K = ${chosenK} · overall average ${fmt(result.score)}</b><br>${ids[pick]} · ${detail.a === null ? "Only shopper in the group. Score = 0 by convention." : `Own group a = ${fmt(detail.a)}, nearest other group b = ${fmt(detail.b)}.<br>Score = (b − a) ÷ larger of a and b ≈ ${fmt(detail.s)}.`}`;
        code.textContent =
          detail.a === null
            ? "# A group with just one shopper\nprint(0)"
            : `# Average distances in standardized units
a = ${detail.a}
b = ${detail.b}
print((b - a) / max(a, b))`;
      }
      if (n === 8) {
        chosenK = Math.min(4, Math.max(2, chosenK));
        const model = fit(chosenK);
        const profiles = model.centres.map(([x, y], j) => [
          "G" + (j + 1),
          members(dozen, model.groups, j).length,
          fmt(x),
          Math.round(y * 1000),
        ]);
        v.innerHTML = table(
          ["Group", "People", "Avg orders", "Avg PKR"],
          profiles,
        );
        v.querySelectorAll("tbody tr")[pick].className = "highlight";
        c.innerHTML =
          choice("profileK", ["K 2", "K 3", "K 4"], [chosenK - 2]) +
          choice(
            "profile",
            profiles.map((r) => r[0]),
            [pick],
          );
        const rows = members(dozen, model.groups, pick);
        o.innerHTML = `<b>G${pick + 1}</b> · ${[...ids].filter((_, i) => model.groups[i] === pick).join(", ")}. ${profiles[pick][2] >= 6 ? "Frequent orders. Test a repeat-order reminder." : profiles[pick][3] >= 6500 ? "Few orders with high total spend. Ask what motivated those purchases." : "Fewer orders and lower spend. What else would you want to know?"} Group numbers have no rank.`;
        code.textContent = `from statistics import mean
group = ${JSON.stringify(rows)}
print(mean(x for x, y in group))
print(mean(y*1000 for x, y in group))`;
      }
    }
    function act(e) {
      const btn = e.target.closest("button"),
        dot = e.target.closest("[data-dot]");
      if (!btn && !dot) return;
      const j = dot
        ? Number(dot.dataset.dot)
        : [...btn.parentElement.children].indexOf(btn);
      const id = btn?.id || btn?.parentElement.id;
      if (n === 0) mode = j;
      if (n === 1) {
        if (id === "clearGroup") manual = [];
        else if (manual.includes(j)) manual = manual.filter((x) => x !== j);
        else if (manual.length < 3) manual.push(j);
      }
      if (n === 2) {
        if (id === "preset") seeds = j ? [0, 5] : [0, 2];
        else if (!seeds.includes(j)) seeds = [seeds[1], j];
      }
      if (n === 3) {
        if (id === "guess") {
          mode = j;
          show = true;
        } else {
          pick = j;
          show = false;
        }
      }
      if (n === 4) {
        if (id === "restart") return open(4, false);
        if (id === "inspect") pick = j;
        if (id === "advance" && !done) {
          if (!phase) {
            centres = centres.map((_, g) => centre(members(six, groups, g)));
            phase = 1;
          } else {
            const next = assign(six, centres);
            changed = [...ids.slice(0, 6)].filter(
              (_, i) => groups[i] !== next[i],
            );
            done = same(groups, next);
            groups = next;
            phase = 0;
            if (!done) round++;
          }
        }
      }
      if (n === 5) mode = j;
      if (n === 6) chosenK = j + 1;
      if (n === 7) {
        if (dot) pick = j;
        else chosenK = j + 2;
      }
      if (n === 8) {
        if (id === "profileK") {
          chosenK = j + 2;
          pick = 0;
        } else pick = j;
      }
      draw();
      if (btn) {
        const replacement = btn.id ? $(id) : $(id)?.children[j];
        replacement?.focus({ preventScroll: true });
      }
    }
    v.onclick = c.onclick = act;
    draw();
  }
  return { lessons, open, fit };
})();
