// Small experiments shared by the chapter navigation and the Python examples.
const experiments = (() => {
  const ai = [
    "AI map",
    "Where does machine learning fit?",
    "<b>Artificial intelligence (AI)</b> is the broad field of making computers perform tasks such as reasoning or recognising objects. Some AI systems follow rules written by people.",
    "<b>Machine learning (ML)</b> is part of AI. It learns patterns from examples. <b>Deep learning</b> is part of ML. It learns through many layers of connected calculations, for example turning pixels into edges, shapes and eventually a room label.",
    "Imagine a property website. Pick a task, then choose the most specific method it uses. Look for who supplied the rules and whether the model learned in many layers.",
    "One website · three methods",
    "Trace the three categories",
  ];
  const fit = [
    "R²",
    "How much better than the average?",
    "Three flats cost 8, 10 and 12 million PKR. Always guessing their average, 10, gives squared misses of 4, 0 and 4. That total of <b>8</b> is our reference for this score. It uses the answers only for evaluation.",
    "<b>R²</b> compares our total squared error with that reference. Divide our total by 8 to find the fraction left, then subtract it from 1. A perfect match scores 1. Matching the reference scores 0. Worse guesses can score below zero.",
    "Start with the flat line. Move to 1, then 2, then 5. Compare R² with RMSE, the square root of the mean squared error. RMSE puts the miss back in millions of PKR.",
    "Three prices · one adjustable line",
    "Compute MAE, MSE, RMSE and R²",
  ];
  const select = [
    "Select",
    "Should we keep every clue?",
    "<b>Feature selection</b> means deciding which inputs to keep. Imagine copying the price of the most similar home. Each table entry shows how far a training home is from our new flat, in scaled steps. Square each gap and add. The smaller total wins.",
    "Size and age describe different things. A second copy of size is <b>redundant</b>. It counts size twice. A randomly assigned listing number is <b>irrelevant</b>, even if two numbers happen to be close.",
    "Start with size. Add age, then try a duplicate or the listing number. The actual price is 14 million PKR. Check the miss, then ask if one validation home is enough to decide.",
    "Compare two neighbours · gaps in scaled units",
    "Choose columns and check a miss",
  ];
  const search = [
    "Sample",
    "What if we can only try two settings?",
    "GridSearchCV checks every allowed combination. Our six choices each need three training rounds. <b>RandomizedSearchCV</b> lets us set a budget called <b>n_iter</b>. With these finite lists, it picks that many different combinations at random.",
    "Both methods use the same three folds. A <b>seed</b> lets us repeat a draw. Fewer trials save work but can miss the best combination. The best result we saw is still a validation result.",
    "Try two draws with seed 12. Switch to 7, then increase the budget to six. Compare average misses and the number of fits. We count the final refit separately.",
    "Nine homes · same folds as Grid",
    "Compare both searches in scikit-learn",
  ];
  function choices(labels, run) {
    const c = $("controls");
    c.innerHTML =
      '<div class="row">' +
      labels.map((t) => `<button>${t}</button>`).join("") +
      "</div>";
    const buttons = [...c.querySelectorAll("button")];
    function pick(j) {
      buttons.forEach((b, i) => {
        b.classList.toggle("active", j === i);
        b.setAttribute("aria-pressed", j === i);
      });
      run(j);
    }
    buttons.forEach((b, i) => (b.onclick = () => pick(i)));
    pick(0);
  }
  function map() {
    const tasks = [
      [
        "An expert system uses written rules to suggest repairs from a list of symptoms.",
        0,
        "Experts wrote the decision rules. No learning was required.",
      ],
      [
        "A straight line learns a price per square foot from earlier listings.",
        1,
        "The slope came from examples. One line needs no stack of neural layers.",
      ],
      [
        "A network learns to spot kitchens in labelled photos using many layers.",
        2,
        "The network learns through many layers. This also makes it ML and AI.",
      ],
    ];
    const names = ["Rule-based AI", "Machine learning", "Deep learning"];
    choices(["Repairs", "Price", "Photos"], (j) => {
      const [task, answer, why] = tasks[j];
      $("visual").innerHTML =
        '<div class="aiNest">AI<div>Machine learning<div>Deep learning</div></div></div><p>' +
        task +
        '</p><div class="row">' +
        names.map((x) => `<button>${x}</button>`).join("") +
        "</div>";
      $("out").textContent = "Choose the most specific method above.";
      $("visual")
        .querySelectorAll("button")
        .forEach(
          (b, k) =>
            (b.onclick = () => {
              $("out").textContent =
                k === answer ? "Correct. " + why : "Try again. " + why;
              $("visual")
                .querySelectorAll("button")
                .forEach((el) => el.classList.toggle("active", el === b));
            }),
        );
      $("code").textContent = `# Classify the method from its description.
# This example does not train a neural network.
learned = ${j === 0 ? "False" : "True"}
many_neural_layers = ${j === 2 ? "True" : "False"}
if learned and many_neural_layers:
    print("Deep learning")
elif learned:
    print("Machine learning")
else:
    print("Rule-based AI")`;
    });
  }
  function score() {
    const c = $("controls");
    c.innerHTML = slider("rise", "Price rise per step · million PKR", 0, 5, 0);
    c.oninput = () => {
      const x = +$("rise").value;
      $("riseV").value = x;
      const actual = [8, 10, 12],
        guesses = [10 - x, 10, 10 + x],
        misses = actual.map((y, j) => Math.abs(y - guesses[j]));
      const total = misses.reduce((s, e) => s + e ** 2, 0);
      const bar = (label, value) =>
        `<div class="auditStat"><span>${label}</span><b>${value}</b></div><div class="auditTrack"><i style="width:${(100 * value) / 18}%"></i></div>`;
      $("visual").innerHTML =
        table(
          ["Sq ft", "Actual", "Guess", "Miss²"],
          actual.map((y, j) => [800 + j * 200, y, guesses[j], misses[j] ** 2]),
        ) +
        bar("Mean guess · total squared error", 8) +
        bar("Your line · total squared error", total) +
        `<div class="pipeBox lit"><b>R² = 1 − ${total} ÷ 8 = ${1 - total / 8}</b>MAE ${fmt(mean(misses))} M · MSE ${fmt(total / 3)} M²<br>RMSE = √(${total} ÷ 3) ≈ ${fmt(Math.sqrt(total / 3))} M</div>`;
      $("out").textContent =
        total === 0
          ? "All three prices match. This alone cannot guarantee good predictions for other homes."
          : total === 8
            ? "Same total squared error as guessing 10. R² is a comparison, not a percentage of correct guesses."
            : total > 8
              ? "The line makes larger squared errors than the flat reference. R² can be negative."
              : "Only 2 of 8 squared-error units remain. That is a 75% reduction on these three homes.";
      $("code").textContent = `from statistics import mean
from math import sqrt

actual = [8, 10, 12]
guess = ${JSON.stringify(guesses)}
errors = [p-y for p, y in zip(guess, actual)]
squared = [e**2 for e in errors]
# MSE averages squared misses. RMSE restores price units.
print("MAE", mean(abs(e) for e in errors))
print("MSE", mean(squared), "RMSE", sqrt(mean(squared)))
# A constant target would make this denominator zero.
reference = sum((y-mean(actual))**2 for y in actual)
print("R²", 1 - sum(squared) / reference)`;
    };
    c.oninput();
  }
  function columns() {
    const gaps = [
      [1, 2],
      [2, 0],
      [1, 2],
      [0, 3],
    ];
    const names = ["Size", "Age", "Size again", "Random ID"];
    choices(["Size", "Size + age", "Add size again", "Add ID instead"], (j) => {
      const selected = [[0], [0, 1], [0, 1, 2], [0, 1, 3]][j];
      const sums = [0, 1].map((i) =>
        selected.reduce((s, k) => s + gaps[k][i] ** 2, 0),
      );
      const a = sums[0] < sums[1],
        price = a ? 10 : 14;
      $("visual").innerHTML =
        table(
          ["Gap", "A · 10 M", "B · 14 M"],
          [
            ...selected.map((k) => [names[k], ...gaps[k]]),
            ["Sum of squares", ...sums],
          ],
        ) +
        `<div class="pipeBox lit"><span>Closest home · ${a ? "A" : "B"}</span><b>Guess ${price} M · miss ${14 - price} M</b></div>`;
      $("out").textContent = [
        "A is closer in size. Would age change the choice?",
        "A scores 1² + 2² = 5. B scores 2² + 0² = 4. B wins.",
        "Counting size twice tips the decision back to A without adding information.",
        "The arbitrary ID changes the winner. Check several validation homes and leave the test set sealed.",
      ][j];
      $("code").textContent = `# Each pair gives the gaps for A and B.
gaps = ${JSON.stringify(selected.map((k) => gaps[k]))}
totals = [sum(pair[i]**2 for pair in gaps)
          for i in range(2)]
# Copy the closer home's recorded price.
prices = [10, 14]
guess = prices[totals.index(min(totals))]
print(totals, guess, abs(guess - 14))`;
    });
  }
  function sample(grid, data) {
    // Prefixes of ParameterSampler draws for these six list-valued options.
    const orders = { 12: [0, 4, 1, 2, 5, 3], 7: [3, 5, 0, 2, 1, 4] };
    let seed = 12;
    const c = $("controls");
    c.innerHTML =
      slider("budget", "Combinations to try", 1, 6, 2) +
      '<div class="row"><button>Seed 12</button><button>Seed 7</button></div>';
    const buttons = [...c.querySelectorAll("button")];
    function update() {
      const k = +$("budget").value;
      $("budgetV").value = k;
      buttons.forEach((b, j) => {
        const on = seed === [12, 7][j];
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on);
      });
      const tried = orders[seed].slice(0, k);
      const best = Math.min(...tried.map((i) => grid[i].avg)),
        all = Math.min(...grid.map((g) => g.avg));
      $("visual").innerHTML =
        '<div class="searchGrid">' +
        table(
          ["Neighbours", "Weights", "Grid MAE", "Sample MAE"],
          grid.map((g, i) => [
            g.n,
            g.rule,
            fmt(g.avg),
            tried.includes(i) ? fmt(g.avg) : "—",
          ]),
        ) +
        `</div><div class="pipeBox lit"><span>Sample · ${k} × 3 = ${3 * k} fits · grid · 18 fits</span><b>Best MAE · ${fmt(best)} vs ${fmt(all)} M</b></div>`;
      $("out").textContent =
        (best === all
          ? "The sample found the grid winner."
          : "The sample missed a slightly better option.") +
        " With one refit each, the totals are " +
        (3 * k + 1) +
        " and 19.";
      $("code").textContent =
        `from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor

homes = ${JSON.stringify(data)}
X = [[size] for size, price in homes]
y = [price for size, price in homes]
options = {"n_neighbors": [1, 2, 3], "weights": ["uniform", "distance"]}
# Same three folds, different search budgets.
model = KNeighborsRegressor(algorithm="brute")
scoring = "neg_mean_absolute_error"
grid = GridSearchCV(model, options, cv=3, scoring=scoring)
sample = RandomizedSearchCV(model, options, cv=3, scoring=scoring,
                            n_iter=${k}, random_state=${seed})
for search in [grid, sample]:
    search.fit(X, y)
    # Flip the negative score back to a positive error.
    print(search.best_params_, -search.best_score_)`;
    }
    buttons.forEach(
      (b, j) =>
        (b.onclick = () => {
          seed = [12, 7][j];
          update();
        }),
    );
    c.oninput = update;
    update();
  }
  return { ai, fit, select, search, map, score, columns, sample };
})();
