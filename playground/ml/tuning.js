// Keep these nine practice rows in the same order as data/practice.csv.
const tuning = (() => {
  const lessons = [
    [
      "Split",
      "Did we get lucky with our split?",
      "Back to house prices. We have nine fictional homes. To guess a price, copy the price of the closest training home in size. The closer our guess, the smaller the mistake.",
      "A single validation set might contain mostly easy examples. Also, changing the split changes which examples the model learns from. We’ll keep the same rule and compare three splits.",
      "Try checking A–C, then G–I. Look at the average miss in millions of PKR (MAE). Which score would you report if you could only see one?",
      "Nine homes · same rule",
      "Measure this split",
    ],
    [
      "Folds",
      "Give every home a turn",
      "A <b>fold</b> is a group of rows. In <b>K-Fold cross-validation</b>, K tells us how many groups to make. K = 3 means we divide nine homes into three groups of three.",
      "Train a fresh model on two groups and check on the third. Rotate the group we hold out. Each home gets checked once and used for training twice. No row plays both roles in the same round.",
      "Step through all three rounds. Follow home E. When do we hide its price from the model?",
      "Three rounds · one turn each",
      "Rotate the validation group",
    ],
    [
      "Average",
      "What score should we report?",
      "We now have one mean absolute error for each fold. Sum the three scores and divide by three. The mean summarizes how the rule performed across different groups.",
      "Keep the individual scores too. A wide spread warns that the answer depends on which homes we check. This exercise reuses a small sample. It cannot guarantee future performance.",
      "Select the most optimistic round. Compare it with the three-round average. Then look at the hardest round. What went wrong for B?",
      "One rule · three scores",
      "Average the fold errors",
    ],
    [
      "Settings",
      "What can we change before training?",
      "A <b>hyperparameter</b> is a setting we choose before fitting. In a decision tree we can set the maximum depth. The tree learns the actual questions and cutoffs from data.",
      "For a neighbour model we can choose how many homes to consult and how much say each gets. Uniform weights give every neighbour an equal say. Distance weights give more say to nearer homes.",
      "Predict B’s price from the six homes D–I. Try one neighbour and then two. B’s real price is 10 million. Does including a second opinion help?",
      "One guess · two settings",
      "Combine neighbour prices",
    ],
    [
      "Grid",
      "How do we compare settings fairly?",
      "List three neighbour counts and two weighting rules. Every possible pairing makes a <b>grid</b> of six candidates. Try each candidate on the same three folds so each gets the same challenge.",
      "<b>GridSearchCV</b> automates this comparison. Six candidates × three folds means 18 fits. Here the smallest mean validation error wins. It only searches the options we supply.",
      "Run one candidate at a time or finish the search. Compare the best setting in round 1 with the best across all three. Do small differences convince you?",
      "Grid search · three folds",
      "Run the same grid",
    ],
    experiments.search,
    [
      "Project",
      "When do we open the test set?",
      "We used validation results to pick the settings. Reporting that winning score as our only evidence can make the model look better than it is. Keep a separate <b>test set</b> for one final check.",
      "With refit enabled, GridSearchCV trains the winner once more on the whole development pool. In Model Tuner, that means 60 homes. Another 12 stay outside every fold and the refit.",
      "Change the number of folds. Check the training and validation sizes, count the fits, then open the lab. Choose settings before revealing any test answers.",
      "Model Tuner · plan the search",
      "Count fits before running",
    ],
  ];
  const data = [
    [600, 6],
    [980, 10],
    [1370, 14],
    [730, 7],
    [1060, 20],
    [1540, 15],
    [815, 8],
    [1240, 12],
    [1750, 18],
  ];
  const ids = "ABCDEFGHI";
  const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const fmt = (x) => Number(x.toFixed(3));
  function round(f, count = 1, weighted = false) {
    const rows = data.map(([size, price], index) => ({
      size,
      price,
      index,
      id: ids[index],
    }));
    const training = rows.filter((r) => Math.floor(r.index / 3) !== f);
    const held = rows.filter((r) => Math.floor(r.index / 3) === f);
    for (const r of held) {
      r.neighbours = training
        .map((t) => ({ ...t, gap: Math.abs(r.size - t.size) }))
        .sort((a, b) => a.gap - b.gap)
        .slice(0, count);
      const weights = r.neighbours.map((t) => (weighted ? 1 / t.gap : 1));
      r.prediction =
        r.neighbours.reduce((s, t, j) => s + t.price * weights[j], 0) /
        weights.reduce((a, b) => a + b, 0);
      r.miss = Math.abs(r.price - r.prediction);
    }
    return { training, held, mae: mean(held.map((r) => r.miss)) };
  }
  const rounds = [0, 1, 2].map((f) => round(f));
  const scores = rounds.map((r) => r.mae);
  const grid = Array.from({ length: 6 }, (_, j) => {
    const n = 1 + Math.floor(j / 2),
      weighted = j % 2 === 1;
    const errors = [0, 1, 2].map((f) => round(f, n, weighted).mae);
    return {
      n,
      rule: weighted ? "Distance" : "Uniform",
      errors,
      avg: mean(errors),
    };
  });
  function choices(id, items, selected) {
    return (
      '<div class="row" id="' +
      id +
      '">' +
      items
        .map(
          (t, j) =>
            `<button aria-pressed="${selected === j}" class="${selected === j ? "active" : ""}">${t}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  function strip(f) {
    return (
      '<div class="homeStrip">' +
      data
        .map(
          ([size, price], i) =>
            `<div class="${Math.floor(i / 3) === f ? "held" : ""}"><b>${ids[i]}</b><span>${size}</span><span>${price} M</span><small>${Math.floor(i / 3) === f ? "Check" : "Train"}</small></div>`,
        )
        .join("") +
      "</div>"
    );
  }
  function open(n) {
    if (n === 5) return experiments.sample(grid, data);
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    let f = 0,
      count = 1,
      weighted = 0,
      runs = 0,
      folds = 3;
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day2/09_model_tuning/README.md">Open Model Tuner lab ↗</a>',
      );
    if (n === 4)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Why does Python use negative errors?</summary><p>Scikit-learn looks for the largest score. An error of 2 is better than 4. Using −2 and −4 puts the smaller error first because −2 is larger. Flip the sign back to show the positive error.</p></details>",
      );
    if (n === 1)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>When should we avoid random folds?</summary><p>For future prices, train on earlier examples and validate on later ones. Keep repeated listings of the same property in one group. For classification with rare labels, stratified folds can preserve the label proportions.</p></details>",
      );
    function draw() {
      const current = rounds[f];
      const base = `# Sizes in square feet, prices in million PKR
homes = ${JSON.stringify(data)}
`;
      if (n === 0 || n === 1) {
        v.innerHTML =
          '<div class="legend">Home · square feet · price in millions</div>' +
          strip(f);
        if (n === 0) {
          v.innerHTML += table(
            ["Check", "Closest", "Guess", "Actual", "Miss"],
            current.held.map((h) => [
              h.id,
              h.neighbours[0].id,
              h.prediction,
              h.price,
              h.miss,
            ]),
          );
          c.innerHTML = choices(
            "fold",
            ["Check A–C", "Check D–F", "Check G–I"],
            f,
          );
          o.innerHTML = `<b>MAE = (${current.held.map((r) => r.miss).join(" + ")}) ÷ 3 ≈ ${fmt(current.mae)} million.</b><br>${["B copies E’s unusually high price. That one error adds 10 million to the total.", "E itself is now held out. Its neighbour B underestimates it.", "This group avoids the large mistake involving B and E."][f]}`;
          code.textContent =
            base +
            `check = homes[${3 * f}:${3 * f + 3}]
train = homes[:${3 * f}] + homes[${3 * f + 3}:]
errors = []
for size, actual in check:
    near = min(train, key=lambda h: abs(h[0]-size))
    errors.append(abs(actual - near[1]))
print(sum(errors) / len(errors))`;
        } else {
          v.innerHTML += table(
            ["Round", "Train", "Check", "MAE"],
            rounds.map((r, j) => [
              j + 1,
              r.training.map((h) => h.id).join(""),
              r.held.map((h) => h.id).join(""),
              j <= f ? fmt(r.mae) : "—",
            ]),
          );
          v.querySelectorAll("tbody tr")[f].className = "highlight";
          c.innerHTML =
            '<div class="row"><button id="previousRound" ' +
            (f === 0 ? "disabled" : "") +
            '>Previous round</button><button class="primary" id="stepRound">' +
            (f === 2 ? "Start over" : "Next round →") +
            "</button></div>";
          o.innerHTML = `<b>${(f + 1) * 3} of 9 homes checked.</b> ${f === 1 ? "E is checked now. Its price stays out of training." : "E helps train this round."} ${f === 2 ? "All nine homes have had a turn." : ""}`;
          code.textContent = `from sklearn.model_selection import KFold
homes = list("ABCDEFGHI")
for train, valid in KFold(3).split(homes):
    print("Train", [homes[i] for i in train])
    print("Check", [homes[i] for i in valid])`;
        }
      }
      if (n === 2) {
        v.innerHTML =
          scores
            .map(
              (s, j) =>
                `<div class="metric"><b>Round ${j + 1}</b><div><span style="width:${(s / 5) * 100}%;background:var(--${j === f ? "orange" : "violet"})"></span></div><b>${fmt(s)}</b></div>`,
            )
            .join("") +
          '<div class="legend">Mean absolute error · millions of PKR</div>';
        c.innerHTML = choices("fold", ["Round 1", "Round 2", "Round 3"], f);
        o.innerHTML = `<b>Mean ≈ (4.333 + 4 + 2) ÷ 3 ≈ ${fmt(mean(scores))} million.</b><br>Round ${f + 1} alone looks ${fmt(Math.abs(current.mae - mean(scores)))} million ${current.mae > mean(scores) ? "worse" : "better"} than the mean. ${f === 0 ? "B was priced at 10, but the rule guessed 20." : ""}`;
        code.textContent = `from statistics import mean
# Use the unrounded fold averages.
print(mean([13/3, 12/3, 6/3]))`;
      }
      if (n === 3) {
        const b = round(0, count, weighted).held[1];
        v.innerHTML =
          '<div class="note">Home B · 980 sq ft · actual price 10 million</div>' +
          table(
            ["Home", "Sq ft", "Gap", "Price"],
            b.neighbours.map((t) => [t.id, t.size, t.gap, t.price]),
          );
        c.innerHTML =
          choices(
            "count",
            ["1 neighbour", "2 neighbours", "3 neighbours"],
            count - 1,
          ) + choices("rule", ["Uniform", "Distance"], weighted);
        o.innerHTML = `<b>Guess ${fmt(b.prediction)} · miss ${fmt(b.miss)} million.</b><br>${weighted ? "Each weight is 1 ÷ size gap. Multiply each price by its weight, add them and divide by the sum of weights." : "(" + b.neighbours.map((t) => t.price).join(" + ") + ") ÷ " + count + " = " + fmt(b.prediction)}`;
        code.textContent = `prices = [${b.neighbours.map((t) => t.price).join(", ")}]
gaps = [${b.neighbours.map((t) => t.gap).join(", ")}]
weights = ${weighted ? "[1 / gap for gap in gaps]" : "[1] * len(prices)"}
total = sum(p*w for p,w in zip(prices, weights))
print(total / sum(weights))`;
      }
      if (n === 4) {
        const tested = grid.slice(0, runs),
          best = tested.reduce((a, b) => (!a || b.avg < a.avg ? b : a), null);
        v.innerHTML =
          '<div class="audit">' +
          table(
            ["No.", "Rule", "R1", "R2", "R3", "Mean"],
            grid.map((g, j) => [
              g.n,
              g.rule,
              ...(j < runs
                ? [...g.errors, g.avg].map(fmt)
                : ["—", "—", "—", "—"]),
            ]),
          ) +
          '</div><div class="legend">No. = neighbours · R = round · lowest mean highlighted</div>';
        if (best)
          v.querySelectorAll("tbody tr")[grid.indexOf(best)].className =
            "highlight";
        c.innerHTML =
          '<div class="row"><button id="one" ' +
          (runs === 6 ? "disabled" : "") +
          '>Run one</button><button class="primary" id="finish" ' +
          (runs === 6 ? "disabled" : "") +
          ">Finish search</button></div>";
        o.innerHTML = `<b>${runs} of 6 candidates · ${runs * 3} of 18 fits.</b><br>${best ? "Lowest mean so far · " + best.n + " with " + best.rule.toLowerCase() + " weights, MAE " + fmt(best.avg) + "." : "Start with a single neighbour."} ${runs === 6 ? "Round 1 alone favours two uniform neighbours. The mean favours three distance-weighted neighbours by a narrow margin." : ""}`;
        code.textContent =
          base +
          `from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
grid = {"n_neighbors": [1, 2, 3],
        "weights": ["uniform", "distance"]}
search = GridSearchCV(KNeighborsRegressor(), grid,
    cv=3, scoring="neg_mean_absolute_error")
search.fit([[x] for x,y in homes], [y for x,y in homes])
print(search.best_params_, -search.best_score_)`;
      }
      if (n === 6) {
        const valid = 60 / folds;
        v.innerHTML =
          table(
            ["Stage", "Training", "Check"],
            [
              ["Each fold", 60 - valid, valid],
              ["Refit winner", 60, "—"],
              ["Final test", "Already fit", 12],
            ],
          ) +
          '<div class="note">Three neighbour counts (1, 3, 5) × two weighting rules. Size, distance and building age are scaled inside each fold.</div>';
        c.innerHTML = choices(
          "folds",
          ["3 folds", "4 folds", "5 folds"],
          folds - 3,
        );
        o.innerHTML = `<b>6 × ${folds} = ${6 * folds} fits + 1 refit.</b> The separate median baseline adds ${folds} fits. The 12 test homes never set the scale or choose a setting.`;
        code.textContent = `# No model fitting is needed to plan the work.
folds = ${folds}
print("Validation rows per fold", 60 // folds)
print("Grid fits plus refit", 3 * 2 * folds + 1)`;
      }
    }
    c.onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn || btn.disabled) return;
      const id = btn.id || btn.parentElement.id,
        j = [...btn.parentElement.children].indexOf(btn);
      if (id === "fold") f = j;
      if (id === "stepRound") f = (f + 1) % 3;
      if (id === "previousRound") f--;
      if (id === "count") count = j + 1;
      if (id === "rule") weighted = j;
      if (id === "one") runs++;
      if (id === "finish") runs = 6;
      if (id === "folds") folds = j + 3;
      draw();
      const replacement = btn.id ? $(id) : $(id)?.children[j];
      replacement?.focus({ preventScroll: true });
    };
    draw();
  }
  return { lessons, open };
})();
