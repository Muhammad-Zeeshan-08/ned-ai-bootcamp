const trees = (() => {
  const lessons = [
    [
      "Build",
      "Would you shortlist this flat?",
      "Imagine you can spend <b>PKR 60,000 a month</b> and want a commute of <b>40 minutes or less</b>. You need both. Which question would you ask first?",
      "A <b>decision tree</b> is a series of questions. Start at the top, called the <b>root</b>. Follow a Yes or No branch until you reach an answer, called a <b>leaf</b>.",
      "Choose the first question and change the flat. Follow the purple path. Can you make the tree stop after one question?",
      "Build a rental checklist",
      "Follow your branches",
    ],
    [
      "Boundary",
      "Why ask two questions?",
      "Chapter 3 used logistic regression. With two plain inputs and a fixed cutoff, its Yes and No regions meet along one straight line. Can one straight line separate these flats?",
      "Each tile is one flat. The straight cutoff illustrates one possible line. Rent increases across the grid and commute increases up it. A tick means the flat meets both limits. The shaded tiles are your rule’s guesses.",
      "Try a straight cutoff on rent in thousands plus minutes. Then switch to your tree. Watch which tiles are wrong.",
      "Nine flats · two ways to decide",
      "Compare the two rules",
    ],
    [
      "Split",
      "Which question helps most?",
      "Suppose a friend gives you the nine past decisions but hides the checklist. A tree can <b>learn</b> by trying different questions. Each question separates the examples into two groups. This is a <b>split</b>.",
      "Look for groups where the answers agree. A group with only Skip answers needs no more questions. A mixed group still has work to do.",
      "Switch the question and cutoff. Count how many groups contain just one colour. Two questions may tie. How could we compare them fairly?",
      "Split nine recorded answers",
      "Separate the examples",
    ],
    [
      "Gini",
      "How mixed is a group?",
      "Imagine drawing one ball, putting it back, then drawing again. <b>Gini impurity</b> is the chance that the two colours differ. All one colour gives zero. An even mix of two colours gives 0.5.",
      "There are two ways to differ. Draw green then orange, or orange then green. Multiply the two shares for each order and add the results.",
      "Try all green, then three of each. Now try four green and two orange, the mix after a useful first split.",
      "Six balls · draw with replacement",
      "Calculate Gini impurity",
    ],
    [
      "Grow",
      "How does the tree grow?",
      "Before splitting, four of nine flats are shortlisted. Each question creates two groups. Compute Gini for each group and give the larger group more weight because it represents more flats.",
      "Choose the lowest weighted impurity. Then repeat inside each mixed group. This is a <b>greedy</b> search. It picks the best next question without trying every possible future tree.",
      "Grow one level at a time. A cutoff halfway between 50k and 70k is 60k. Rent and commute tie here, so we try rent first. Look for the group that still needs a question.",
      "Learn the hidden checklist",
      "Score the first rent split",
    ],
    [
      "Depth",
      "Can a tree learn too much?",
      "Now try <b>LoanLens</b>. We have 20 fictional training cases with income, monthly debt payments and a recorded Yes or No. We want to reproduce those past labels. Some are inconsistent.",
      "<b>Depth</b> limits how many questions the tree may ask on one path. More questions can memorise unusual cases. Check accuracy, the share of correct answers, on eight separate validation cases.",
      "Slide from one to four questions. Find the depth with the most validation answers right. What happens if you only trust the training score?",
      "LoanLens · training vs validation",
      "Calculate both accuracies",
    ],
    [
      "Explain",
      "Why did the tree say that?",
      "Follow the two-question tree that did best on validation. Each branch compares one monthly amount with a learned cutoff. Here 20k means PKR 20,000. A leaf uses the most common recorded answer among training cases that reached it.",
      "This path explains the model’s calculation. It cannot tell us why anyone made a past decision. Historical labels can reflect bias. These invented examples are for learning only.",
      "Change one value at a time. Try debt payments of 25k and then 30k. How does the second question change? Build the complete LoanLens app in the lab.",
      "LoanLens · trace one fictional case",
      "Run the learned questions",
    ],
  ];
  const flats = [30, 50, 70].flatMap((r) =>
    [10, 30, 50].map((t) => [r, t, Number(r <= 60 && t <= 40)]),
  );
  const questions = ["Rent ≤ 60k?", "Commute ≤ 40 min?"];
  const dots = (yes, no) =>
    '<div class="balls" aria-label="' +
    yes +
    " green and " +
    no +
    ' orange">' +
    "<span>✓</span>".repeat(yes) +
    '<span class="skip">×</span>'.repeat(no) +
    "</div>";
  const legend = '<div class="legend">✓ Shortlist　× Skip</div>';
  const gini = (n, total) => (2 * n * (total - n)) / (total * total);
  const total = (rows) => rows.reduce((s, r) => s + r[2], 0);
  function split(rows, f, t) {
    const groups = [
      rows.filter((r) => r[f] <= t),
      rows.filter((r) => r[f] > t),
    ];
    return {
      f,
      t,
      groups,
      score: groups.reduce(
        (s, g) => s + (g.length * gini(total(g), g.length)) / rows.length,
        0,
      ),
    };
  }
  function best(rows) {
    let choice;
    for (const f of [0, 1]) {
      const vals = [...new Set(rows.map((r) => r[f]))].sort((a, b) => a - b);
      for (let j = 1; j < vals.length; j++) {
        const candidate = split(rows, f, (vals[j] + vals[j - 1]) / 2);
        if (!choice || candidate.score < choice.score) choice = candidate;
      }
    }
    return choice;
  }
  function train(rows, depth) {
    const leaf = { label: Number(total(rows) > rows.length / 2), rows };
    if (!depth || !total(rows) || total(rows) === rows.length) return leaf;
    const q = best(rows);
    return q
      ? { ...leaf, ...q, children: q.groups.map((g) => train(g, depth - 1)) }
      : leaf;
  }
  function predict(tree, row) {
    while (tree.children) tree = tree.children[Number(row[tree.f] > tree.t)];
    return tree.label;
  }
  // Same fictional training and validation rows as data/fictional_cases.csv.
  const examples = [40, 60, 80, 100, 120].flatMap((a, j) =>
    [10, 20, 30, 40].map((b, k) => [
      a,
      b,
      Number(["0000", "0100", "1100", "1100", "1101"][j][k]),
    ]),
  );
  const checks = [
    [45, 15, 0],
    [55, 20, 0],
    [65, 20, 0],
    [85, 15, 1],
    [95, 20, 1],
    [95, 35, 0],
    [115, 40, 0],
    [115, 15, 1],
  ];
  const countNodes = (t) =>
    t.children
      ? 1 + t.children.reduce((sum, node) => sum + countNodes(node), 0)
      : 0;
  function diagram(tree, names, labels, row) {
    function node(t, active) {
      const mark = active ? "on" : "";
      const text = t.children
        ? names[t.f] +
          " ≤ " +
          t.t +
          (names[t.f] === "Commute" ? " min" : "k") +
          "?"
        : labels[t.label];
      const meta = t.rows
        ? "<small>" +
          total(t.rows) +
          " Yes · " +
          (t.rows.length - total(t.rows)) +
          " No</small>"
        : "";
      return (
        '<div class="twig"><div class="branch ' +
        mark +
        '">' +
        text +
        meta +
        "</div>" +
        (t.children
          ? '<div class="fork">' +
            t.children
              .map((child, k) => {
                const lit = active && Number(row[t.f] > t.t) === k;
                return (
                  '<div class="arm ' +
                  (lit ? "lit" : "") +
                  '"><span>' +
                  (k ? "No" : "Yes") +
                  "</span>" +
                  node(child, lit) +
                  "</div>"
                );
              })
              .join("") +
            "</div>"
          : "") +
        "</div>"
      );
    }
    return '<div class="tree">' + node(tree, !!row) + "</div>";
  }
  function options(items, id) {
    return (
      '<div class="row" id="' +
      id +
      '">' +
      items.map((t) => "<button>" + t + "</button>").join("") +
      "</div>"
    );
  }
  function open(n) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    let f = 0,
      level = 0;
    const range = (id, label, min, max, value, step = 1) =>
      slider(id, label, min, max, value, step);
    if (n === 0)
      c.innerHTML =
        options(questions, "choose") +
        range("rent", "Monthly rent · PKR thousands", 30, 80, 50, 5) +
        range("time", "Commute · minutes", 10, 60, 30, 5);
    if (n === 1)
      c.innerHTML =
        options(["Straight cutoff", "Decision tree"], "choose") +
        range("limit", "Straight cutoff", 40, 120, 80, 10);
    if (n === 2)
      c.innerHTML =
        options(["Rent", "Commute"], "choose") +
        options(["Lower cutoff", "Higher cutoff"], "which");
    if (n === 3)
      c.innerHTML = range("balls", "Green balls out of six", 0, 6, 4);
    if (n === 4)
      c.innerHTML =
        '<div class="row"><button id="grow" class="primary">Ask the first question</button><button id="undo">Back one level</button></div>';
    if (n === 5)
      c.innerHTML = range("depth", "Maximum questions per path", 1, 4, 1);
    if (n === 6) {
      c.innerHTML =
        range("income", "Monthly income · PKR thousands", 40, 120, 90, 5) +
        range("debt", "Monthly debt payments · PKR thousands", 10, 40, 20, 5);
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day1/04_decision_trees/README.md">Open LoanLens lab ↗</a>',
      );
    }
    const read = (id) => +$(id).value;
    function draw() {
      c.querySelectorAll("input").forEach(
        (el) => ($(el.id + "V").value = el.value),
      );
      for (const [id, value] of [
        ["choose", f],
        ["which", level],
      ])
        c.querySelectorAll("#" + id + " button").forEach((el, j) => {
          el.classList.toggle("active", value === j);
          el.setAttribute("aria-pressed", value === j);
        });
      if (n === 0) {
        const row = [read("rent"), read("time")],
          limits = [60, 40];
        const branch = (j, yes) => ({
          f: j,
          t: limits[j],
          children: [yes, { label: 0 }],
        });
        const tree = branch(f, branch(1 - f, { label: 1 }));
        v.innerHTML = diagram(
          tree,
          ["Rent", "Commute"],
          ["Skip", "Shortlist"],
          row,
        );
        const pass = row[f] <= limits[f];
        o.innerHTML =
          "<b>" +
          (predict(tree, row) ? "Shortlist" : "Skip") +
          "</b> · " +
          (pass
            ? "Two questions. The first answer was Yes."
            : "One question. The first No is enough to stop.") +
          " Switching the order can save a question without changing the result.";
        code.textContent = `# Monthly rent in thousands and commute in minutes
rent, minutes = ${row.join(", ")}
if ${["rent <= 60", "minutes <= 40"][f]}:
    if ${["rent <= 60", "minutes <= 40"][1 - f]}:
        print("Shortlist")
    else:
        print("Skip")
else:
    print("Skip")`;
      }
      if (n === 1) {
        const t = read("limit");
        $("limit").disabled = !!f;
        let wrong = 0;
        v.innerHTML =
          '<div class="flatGrid">' +
          [50, 30, 10]
            .map(
              (time) =>
                "<b>" +
                time +
                " min</b>" +
                flats
                  .filter((r) => r[1] === time)
                  .map(([r, s, y]) => {
                    const guess = f ? r <= 60 && s <= 40 : r + s <= t;
                    const miss = guess !== !!y;
                    if (miss) wrong++;
                    return (
                      '<div class="' +
                      (guess ? "shade " : "") +
                      (miss ? "miss" : "") +
                      '">' +
                      (y ? "✓" : "×") +
                      (miss ? " error" : "") +
                      "</div>"
                    );
                  })
                  .join(""),
            )
            .join("") +
          "<b>Rent</b><b>30k</b><b>50k</b><b>70k</b></div>" +
          legend +
          '<div class="legend">Shaded = predicted shortlist</div>';
        o.innerHTML = `<b>${9 - wrong} of 9 correct.</b> The 50k, 30-minute flat sits halfway between two Skips (30k, 50 min and 70k, 10 min). A straight line cannot put that middle point on the opposite side from both ends.`;
        code.textContent = `# Try the middle flat. The sum is a toy score.
rent, minutes = 50, 30
print("Line", rent + minutes <= ${t})
print("Tree", rent <= 60 and minutes <= 40)`;
      }
      if (n === 2) {
        const t = (f ? 20 : 40) + level * 20;
        const q = split(flats, f, t);
        v.innerHTML =
          '<div class="pool">All nine flats' +
          dots(4, 5) +
          '</div><div class="pool"><b>' +
          (f ? "Commute" : "Rent") +
          " ≤ " +
          t +
          (f ? " minutes" : "k") +
          "?</b></div>" +
          q.groups
            .map(
              (g, j) =>
                '<div class="pool">' +
                (j ? "No" : "Yes") +
                " branch · " +
                total(g) +
                " shortlist, " +
                (g.length - total(g)) +
                " skip" +
                dots(total(g), g.length - total(g)) +
                "</div>",
            )
            .join("") +
          legend;
        o.innerHTML = level
          ? "One group contains only Skips. We can stop on that branch."
          : "Both groups contain mixed answers. Try the higher cutoff.";
        code.textContent = `# Each pair is (rent in thousands, minutes).
flats = [(r, m) for r in (30, 50, 70)
         for m in (10, 30, 50)]
for rent, minutes in flats:
    print(rent, minutes, "Yes" if ${f ? "minutes" : "rent"} <= ${t} else "No")`;
      }
      if (n === 3) {
        const a = read("balls"),
          b = 6 - a;
        v.innerHTML =
          '<div class="pool big">' +
          dots(a, b) +
          legend +
          "</div>" +
          table(
            ["Draw order", "Chance"],
            [
              ["Green → orange", a + "/6 × " + b + "/6"],
              ["Orange → green", b + "/6 × " + a + "/6"],
            ],
          );
        o.innerHTML = `<b>Gini = ${2 * a * b}/36 ≈ ${fmt(gini(a, 6))}</b>. ${a * b ? "The colours can differ." : "Every draw has the same colour. This group is pure."}`;
        code.textContent = `green = ${a} / 6
orange = 1 - green
# Both orders count.
print(green * orange + orange * green)`;
      }
      if (n === 4) {
        const tree = train(flats, level);
        v.innerHTML =
          diagram(tree, ["Rent", "Commute"], ["Skip", "Shortlist"]) +
          '<div class="legend">Counts show recorded labels. Yes = shortlist.</div>';
        $("grow").disabled = level === 2;
        $("undo").disabled = !level;
        $("grow").textContent = [
          "Ask the first question",
          "Split the mixed group",
          "All leaves pure",
        ][level];
        o.innerHTML = [
          "<b>One leaf.</b> With no questions, predict the majority, Skip. Gini = 2 × 4/9 × 5/9 ≈ 0.494.",
          "<b>Rent ≤ 60k?</b> Weighted Gini = 6/9 × 0.444 + 3/9 × 0 ≈ 0.296. Rent ≤ 40k gives 0.444, so 60k separates the answers better.",
          "<b>Commute ≤ 40 minutes?</b> The six remaining flats split into four Shortlists and two Skips. Every leaf now has Gini 0.",
        ][level];
        code.textContent = `# Six flats on the Yes branch, three on No
yes = 2 * (4/6) * (2/6)
no = 0  # all three are Skips
print((6/9)*yes + (3/9)*no)`;
      }
      if (n === 5) {
        const d = read("depth"),
          tree = train(examples, d);
        const correct = (rows) =>
          rows.filter((r) => predict(tree, r) === r[2]).length;
        const a = correct(examples),
          b = correct(checks);
        v.innerHTML =
          [
            ["Training", a, 20],
            ["Validation", b, 8],
          ]
            .map(
              ([label, hits, num]) =>
                `<p><b>${label}</b> · ${hits} of ${num} right (${(hits / num) * 100}%)</p><div class="meter"><div style="width:${(hits / num) * 100}%;background:var(--${num === 20 ? "violet" : "green"})"></div></div>`,
            )
            .join("") +
          "<p>Questions across the whole tree · " +
          countNodes(tree) +
          "</p>";
        o.innerHTML = [
          "",
          "<b>Underfitting.</b> One question misses a useful pattern. Allow a second question.",
          "All eight validation labels match. Eight examples are too few to guarantee future performance.",
          "One more training answer is correct, but validation slips. This is a sign of overfitting.",
          "<b>Overfitting.</b> All 20 practice answers are right, yet three validation cases are wrong. Try depth two again.",
        ][d];
        code.textContent = `# Count correct guesses, then divide by all cases.
print("Training", ${a} / 20)
print("Validation", ${b} / 8)`;
      }
      if (n === 6) {
        const row = [read("income"), read("debt")],
          tree = train(examples, 2);
        v.innerHTML = diagram(
          tree,
          ["Income", "Debt payments"],
          ["No", "Yes"],
          row,
        );
        o.innerHTML =
          "<b>Predicted historical label · " +
          (predict(tree, row) ? "Yes" : "No") +
          "</b><br>" +
          (row[1] <= 25
            ? "Debt ≤ 25k, then income " + (row[0] <= 70 ? "≤ 70k." : "> 70k.")
            : "Debt > 25k, then income " +
              (row[0] <= 110 ? "≤ 110k." : "> 110k.") +
              " Both leaves predict No. The tree separated eight No cases from a tie. Ties go to No here.");
        code.textContent = `# Reproduce the depth-two tree.
income, debt = ${row.join(", ")}
if debt <= 25:
    print("No" if income <= 70 else "Yes")
else:
    if income <= 110:
        print("No")  # 8 No, 0 Yes
    else:
        print("No")  # 1 No, 1 Yes`;
      }
    }
    c.oninput = draw;
    c.querySelectorAll("#choose button").forEach(
      (el, j) =>
        (el.onclick = () => {
          f = j;
          draw();
        }),
    );
    c.querySelectorAll("#which button").forEach(
      (el, j) =>
        (el.onclick = () => {
          level = j;
          draw();
        }),
    );
    if (n === 4) {
      $("grow").onclick = () => {
        level++;
        draw();
      };
      $("undo").onclick = () => {
        level--;
        draw();
      };
    }
    draw();
  }
  return { lessons, open, train };
})();
