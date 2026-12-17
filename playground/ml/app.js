const $ = (id) => document.getElementById(id);
const train = [
    [500, 6],
    [800, 8],
    [1000, 11],
    [1500, 15],
  ],
  validation = [
    [1200, 13],
    [1400, 14],
  ];
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const fmt = (n) => Number(n.toFixed(3));
const price = (s) => (m * s) / 1000 + b;
const errors = () => train.map(([s, y]) => price(s) - y);
const loss = () => mean(errors().map((e) => e * e));
const mae = (rows, fn) => mean(rows.map(([s, y]) => Math.abs(fn(s) - y)));
function step() {
  const e = errors();
  m -= 0.2 * mean(e.map((v, i) => (2 * v * train[i][0]) / 1000));
  b -= 0.2 * mean(e.map((v) => 2 * v));
  count++;
}
const foundations = [
  experiments.ai,
  [
    "Pattern",
    "Can you guess a home’s price?",
    "In Week 2 you used a price to find similar homes in Karachi. Today a seller leaves the price blank. How could we fill it in?",
    "<b>Machine learning</b> means using examples to learn a rule for a new case. First, play the part of the learner. These four made-up homes follow a perfect pattern. One million PKR is 10 lakh.",
    "Move the slider to your guess for 1,200 sq ft. Check it, then see how Python finds the same pattern.",
    "A street in Karachi",
    "Find the rate from examples",
    `# Each pair is (square feet, million PKR)
homes = [(500, 5), (800, 8), (1000, 10), (1500, 15)]
# Each home gives one price per square foot.
rates = [p / s for s, p in homes]
rate = sum(rates) / len(rates)
print(1200 * rate)`,
  ],
  [
    "Clues",
    "What does the computer get to see?",
    "If we write “multiply size by 0.01”, we supply the rate. In the last step Python learned that rate from examples. We still chose the kind of rule to try.",
    "A <b>feature</b> is a clue we know when making a guess. A <b>target</b> is the answer we want. Remember vectors? [500, 1] holds two clues in order, size and bedrooms. Price stays separate.",
    "Now switch to a second street. These practice homes are less predictable. Home A now costs 6 million. Pick the column we want to predict.",
    "Four homes with known answers",
    "Separate clues from answers",
    `# One row per home, always size then bedrooms
X = [[500, 1], [800, 2], [1000, 2], [1500, 3]]
# One known price for each row
y = [6, 8, 11, 15]
print(X[0], y[0])`,
  ],
  [
    "Tasks",
    "What kind of answer do we need?",
    "Learning from examples with known answers is called <b>supervised learning</b>. Predicting a number like price is <b>regression</b>. Predicting a category like rented or vacant is <b>classification</b>.",
    "Sometimes nobody has given us answers. Looking for groups of similar homes using their features alone is an example of <b>unsupervised learning</b>.",
    "Choose a task for each request. Think about what you want the computer to return.",
    "Three requests from a property agent",
  ],
  [
    "Split",
    "Why hide some answers?",
    "Imagine practising for an exam and then taking the exact same questions. A high score might mean you memorised them.",
    "<b>Training</b> homes teach the rule. <b>Validation</b> homes help us choose between rules. <b>Test</b> homes give the chosen rule a final check. Using that last score to keep changing the rule spoils the check.",
    "Open the groups in order. We’ll keep G and H sealed until the mini project.",
    "Eight homes · three jobs",
    "Keep examples separate",
    `# Letters refer to distinct homes.
train = ["A", "B", "C", "D"]
validation = ["E", "F"]
test = ["G", "H"]
# No home should appear twice.
assert len(set(train + validation + test)) == 8`,
  ],
  [
    "Baseline",
    "How good is a simple guess?",
    "A <b>baseline</b> is a simple rule to beat. Give every home the middle training price, called the <b>median</b>. Sort 6, 8, 11, 15. The middle two are 8 and 11, so use (8 + 11) ÷ 2 = 9.5.",
    "An <b>absolute error</b> is how far a guess misses, in either direction. Average those distances to get <b>mean absolute error</b> (MAE). That tells a seller how large a typical miss was on these examples.",
    "Try a fixed guess of 14. See why an overestimate and an underestimate should both count.",
    "Validation · millions of PKR",
    "Measure the average miss",
  ],
  [
    "Leakage",
    "Can a perfect score fool us?",
    "A colleague offers a shortcut. Multiply the home’s price per square foot by its size. Try it on E, listed at 13 million.",
    "Where did that rate come from? Dividing E’s own asking price by its size. Using information that would be unavailable when we need the prediction is called <b>data leakage</b>.",
    "Choose a clue. Then build <b>Leakage Detective</b> to check more clues and compare two usable rules on fresh homes.",
    "Chapter 01 · Leakage Detective",
  ],
];
const regression = [
  [
    "Line",
    "Can a line beat one fixed guess?",
    "A fixed price ignores size. <b>Linear regression</b> learns a straight line from examples so the guess can grow as homes get bigger. Each green dot is one home. Read its size across and its price up.",
    "For easier arithmetic, count size in thousands of square feet. For 1,200 sq ft we use 1.2. The <b>slope</b> tells us how much the price rises for each extra 1,000 sq ft. The <b>intercept</b> shifts every guess up or down. It’s the predicted price at size zero. That’s a starting point for the arithmetic, even if a zero-size home makes no sense.",
    "Set slope to zero. The line goes flat. Now try 10 and move the intercept. Watch the orange prediction.",
    "Predict a 1,200 sq ft home",
    "Calculate the orange point",
  ],
  [
    "Errors",
    "How far did the line miss?",
    "Read the line at 500 sq ft. Compare that guess with the green dot for home A. The vertical gap shows the size of the mistake.",
    "We’ll use <b>signed error</b> = guess − actual. A negative result means we guessed too low. A positive result means we guessed too high. We keep the sign because it tells us which way to adjust.",
    "Pick another home. Can you make its gap disappear? Check whether the other gaps disappear too.",
    "Training · four known prices",
    "Measure one signed mistake",
  ],
  [
    "Loss",
    "Which line fits all four homes?",
    "We need a single number to compare lines. A <b>loss</b> measures how badly a rule misses. Here we multiply each mistake by itself, then average. That’s <b>mean squared error</b> (MSE).",
    "A miss of −2 becomes 4. A miss of +1 becomes 1. Both count and large mistakes cost extra. MSE is in squared units, so we’ll still report MAE to sellers in millions of PKR.",
    "Try slope 10 and intercept 0. Can you get the training MSE below 0.5?",
    "Training · squared mistakes",
    "Calculate mean squared error",
  ],
  [
    "Learn",
    "How does the computer turn the knobs?",
    "Imagine a hill where height is loss. A <b>gradient</b> tells us how loss would change if we nudged each knob. A positive value means turning that knob up raises loss locally, so we turn it down.",
    "<b>Gradient descent</b> repeats small downhill adjustments. Our step size, called the learning rate, is 0.2. For each knob we subtract 0.2 × its gradient. Both changes use the same four errors.",
    "Start with your line or reset to the Python example. Take one step and compare the loss before and after. Run more steps to see why improvement eventually slows.",
    "Learn from training homes only",
    "Move both knobs one step",
  ],
  [
    "Compare",
    "Does it work on new homes?",
    "Imagine studying for a quiz. Learning just one answer misses the pattern. Memorising every practice answer can still leave you stuck when the questions change.",
    "<b>Underfitting</b> happens when a rule is too simple to learn a useful pattern. <b>Overfitting</b> happens when it learns the quirks of the practice examples so closely that it struggles on new ones.",
    "Choose each rule. Training means practice homes. Validation means new homes. Lower error is better. Which rule would you take to the final test?",
    "Choose a rule · MAE in millions",
    "Check the fitted line on E and F",
  ],
  experiments.fit,
  [
    "Project",
    "Build your own PlotPrice",
    "Bring back 20 cleaned listings from the Week 2 Karachi exercise. The numbers have changed. We must learn a fresh line using the same steps.",
    "Fit on 10 homes. Compare the line with a middle-price baseline on 5 validation homes. Check the winner once on the last 5. Look at the biggest miss. Could location explain part of it?",
    "Open the lab and build the estimate, comparison and downloadable error report. These fictional prices are for practice.",
    "Chapter 02 · PlotPrice",
  ],
];
const lessons = [
  ...foundations,
  ...regression,
  ...logistic.lessons,
  ...trees.lessons,
  ...evaluation.lessons,
  ...forest.lessons,
  ...features.lessons,
  ...clustering.lessons,
  ...tuning.lessons,
  ...pipelines.lessons,
  ...inference.lessons,
  ...inspection.lessons,
];
let i, m, b, count, selected, initialLoss;
const table = (heads, rows) =>
  "<table><thead><tr>" +
  heads.map((h) => "<th>" + h + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map((r) => "<tr>" + r.map((c) => "<td>" + c + "</td>").join("") + "</tr>")
    .join("") +
  "</tbody></table>";
const slider = (id, label, min, max, value, inc = 1) =>
  `<label for="${id}">${label}<output id="${id}V">${value}</output></label><input type="range" id="${id}" min="${min}" max="${max}" step="${inc}" value="${value}">`;
const buttons = (items, action) =>
  items
    .map((t, j) => `<button onclick="${action}(${j})">${t}</button>`)
    .join("");
const chapters = [
  { slug: "foundations", length: foundations.length },
  { slug: "regression", length: regression.length },
  { slug: "logistic", length: logistic.lessons.length },
  { slug: "trees", length: trees.lessons.length },
  { slug: "evaluation", length: evaluation.lessons.length },
  { slug: "forest", length: forest.lessons.length },
  { slug: "features", length: features.lessons.length },
  { slug: "clustering", length: clustering.lessons.length },
  { slug: "tuning", length: tuning.lessons.length },
  { slug: "pipelines", length: pipelines.lessons.length },
  { slug: "inference", length: inference.lessons.length },
  { slug: "inspection", length: inspection.lessons.length },
];
function go(n) {
  for (const chapter of chapters) {
    if (n < chapter.length) {
      location.hash = chapter.slug + (n ? "-" + (n + 1) : "");
      return;
    }
    n -= chapter.length;
  }
}
function render(reset = false) {
  const previous = i;
  const [slug, number] = location.hash.slice(1).split("-");
  const chapter = Math.max(
    0,
    chapters.findIndex((item) => item.slug === slug),
  );
  const start = chapters
    .slice(0, chapter)
    .reduce((sum, item) => sum + item.length, 0);
  const length = chapters[chapter].length;
  const requested = Number(number);
  i =
    start +
    (Number.isInteger(requested) && requested > 0 && requested <= length
      ? requested - 1
      : 0);
  const local = i - start;
  if (
    reset ||
    !(chapter === 1 && local > 0 && local <= 3 && i === previous + 1)
  ) {
    m = 8;
    b = 1;
  }
  initialLoss = loss();
  count = 0;
  selected = 0;
  const [, title, first, second, prompt, label, goal, code] = lessons[i];
  document
    .querySelectorAll("nav a")
    .forEach((a, j) => a.classList.toggle("active", j === chapter));
  const day = chapter < 6 ? 1 : 2;
  document.querySelectorAll(".days a").forEach((link, index) => {
    link.classList.toggle("active", index + 1 === day);
    if (index + 1 === day) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  document.querySelector("nav").dataset.day = day;
  document.querySelectorAll("nav a").forEach((link, index) => {
    link.hidden = index < 6 !== (day === 1);
    if (index === chapter) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  $("steps").innerHTML = lessons
    .slice(start, start + length)
    .map(
      ([name], j) =>
        `<button aria-label="${name}" class="${start + j <= i ? "done" : ""} ${start + j === i ? "active" : ""}" onclick="go(${start + j})">${j + 1}<span> · ${name}</span></button>`,
    )
    .join("");
  $("story").innerHTML =
    `<small>WEEK 3 · DAY ${day} &nbsp; / &nbsp; CHAPTER ${String(chapter + 1).padStart(2, "0")} &nbsp; / &nbsp; ${i - start + 1} OF ${length}</small><h1>${title}</h1><p>${first}</p><p>${second}</p><div class="note">${prompt}</div>` +
    (goal
      ? `<details><summary>Show code · ${goal}</summary><p>Run with Python 3${chapter === 10 ? " from 11_model_inference with Week 3 packages" : (chapter === 9 && local > 0) || (chapter === 8 && local === 5) ? " with Week 3 packages" : chapter === 1 && (local === 2 || local === 3) ? " and NumPy" : ""}.</p><pre id="code"></pre></details>`
      : "");
  if (code) $("code").textContent = code;
  if (chapter === 1 && local === 3)
    $("story").insertAdjacentHTML(
      "beforeend",
      `<details><summary>Where do the two corrections come from?</summary>
  <p>Raise the intercept by 1 and every guess rises by 1. Raise the slope by 1 and A rises by 0.5 while D rises by 1.5. Bigger homes feel a bigger change.</p>
  <p>For squared mistakes the local rate of change is twice the signed error. Average those rates for the intercept. For the slope, multiply each rate by that home’s size in thousands before averaging.</p>
  <div id="gradient"></div></details>`,
    );
  $("label").textContent = label;
  $("back").disabled = i === 0;
  $("next").textContent =
    i === lessons.length - 1
      ? "Start again ↺"
      : "Next · " +
        (i - start + 1 === length
          ? document
              .querySelectorAll("nav a")
              [chapter + 1].textContent.split(" · ")[1]
          : lessons[i + 1][0]) +
        " →";
  $("next").onclick = () => go((i + 1) % lessons.length);
  $("back").onclick = () => go(i - 1);
  const v = $("visual"),
    c = $("controls"),
    o = $("out");
  c.oninput = null;
  c.onclick = v.onclick = null;
  v.innerHTML = c.innerHTML = o.innerHTML = "";
  if (chapter === 11) return inspection.open(i - start);
  if (chapter === 10) return inference.open(i - start);
  if (chapter === 9) return pipelines.open(i - start);
  if (chapter === 8) return tuning.open(i - start);
  if (chapter === 7)
    return clustering.open(i - start, reset || previous !== i - 1);
  if (chapter === 6)
    return features.open(i - start, reset || previous !== i - 1);
  if (chapter === 5) return forest.open(i - start);
  if (chapter === 4)
    return evaluation.open(i - start, reset || previous !== i - 1);
  if (chapter === 3) return trees.open(i - start);
  if (chapter === 2)
    return logistic.open(
      local,
      reset || previous < start || previous === undefined,
    );
  if (chapter === 0 && local === 0) return experiments.map();
  if (chapter === 1 && local === 5) return experiments.score();
  if (local === length - 1) {
    const path = chapter === 0 ? "01_ml_foundations" : "02_linear_regression";
    $("story").insertAdjacentHTML(
      "beforeend",
      `<a href="../../week3/day1/${path}/README.md">Open chapter lab ↗</a>`,
    );
  }
  if (chapter === 0) {
    if (local === 1) {
      v.innerHTML = table(
        ["Home", "Sq ft", "Million PKR"],
        [
          ["A", 500, 5],
          ["B", 800, 8],
          ["C", 1000, 10],
          ["D", 1500, 15],
          ["New", 1200, "?"],
        ],
      );
      v.querySelector("tbody tr:last-child").className = "highlight";
      c.innerHTML =
        slider("guess", "My guess · million PKR", 1, 20, 9) +
        '<button class="primary" id="check">Check my guess</button>';
      $("guess").oninput = () => {
        $("guessV").value = $("guess").value;
        o.textContent = "How many square feet does 1 million buy?";
      };
      $("guess").oninput();
      $("check").onclick = () => {
        o.innerHTML =
          (+$("guess").value === 12
            ? "You found the pattern!"
            : "Your guess was " +
              $("guess").value +
              " million. Look at A. 500 ÷ 5 = 100.") +
          " Each 100 sq ft adds 1 million. 1,200 ÷ 100 = <b>12 million PKR</b>. This rule fits our imaginary street.";
      };
    }
    if (local === 2) {
      v.innerHTML = table(
        ["Sq ft", "Bedrooms", "Million PKR"],
        train.map(([s, y], j) => [s, [1, 2, 2, 3][j], y]),
      );
      c.innerHTML =
        '<div class="row">' +
        buttons(["Size", "Bedrooms", "Price"], "clue") +
        "</div>";
      o.textContent = "Which value would be blank on a new listing?";
    }
    if (local === 3) {
      v.innerHTML = [
        "Predict the rent in PKR",
        "Predict rented or vacant",
        "Find groups without labels",
      ]
        .map(
          (q, j) =>
            `<p><b>${q}</b></p><div class="row">${buttons(["Regression", "Classification", "Grouping"], "task" + j)}</div><div id="answer${j}"></div>`,
        )
        .join("");
      o.textContent = "A number, a category or a group you discover?";
    }
    if (local === 4) split(0);
    if (local === 5) {
      c.innerHTML = slider(
        "fixed",
        "Guess for both homes · millions",
        6,
        16,
        9.5,
        0.5,
      );
      $("fixed").oninput = baseline;
      baseline();
    }
    if (local === 6) {
      v.innerHTML = table(
        ["Home", "Sq ft", "Million PKR"],
        [
          ["E", 1200, 13],
          ["New", 1200, "?"],
        ],
      );
      c.innerHTML = buttons(
        ["Use floor area", "Use this listing’s price per sq ft"],
        "audit",
      );
      o.textContent = "You are visiting the new home before a price is set.";
    }
    return;
  }
  if (local <= 3) {
    c.innerHTML =
      (local === 1
        ? '<div class="row">' + buttons(["A", "B", "C", "D"], "pick") + "</div>"
        : "") +
      (local === 3
        ? '<div class="row">' +
          buttons(["1 step", "10 steps", "100 steps"], "learn") +
          "</div>"
        : slider("slope", "Slope", 0, 14, m, 0.1) +
          slider("offset", "Intercept", -2, 10, b, 0.1));
    c.oninput = () => {
      if (local <= 2) {
        m = +$("slope").value;
        b = +$("offset").value;
        draw();
      }
    };
    draw();
  }
  if (local === 4) {
    for (let j = 0; j < 500; j++) step();
    c.innerHTML =
      '<div class="row">' +
      buttons(["Middle price", "Memorise", "Fitted line"], "compare") +
      "</div>";
    compare(0);
  }
  if (local === 6) {
    v.innerHTML = table(
      ["Listing", "Area", "Sq ft", "PKR M"],
      [
        ["H101", "DHA Phase 6", 1850, 42],
        ["H109", "PECHS", 1800, 36],
        ["H113", "Gulshan-e-Iqbal", 1550, 23],
      ],
    );
    c.innerHTML = buttons(
      ["Which two sizes are closest?", "Reveal the price gap"],
      "project",
    );
    project(0);
  }
}
function project(n) {
  $("out").textContent = n
    ? "H101 and H109 are only 50 sq ft apart, but their asking prices differ by 6 million. Size alone leaves a lot unexplained."
    : "Compare the three training listings. Would you expect similar prices for similar sizes?";
}
function clue(n) {
  $("out").textContent = [
    "Size is already measured. We can give it to the model.",
    "We can count bedrooms before pricing. This is another feature.",
    "Exactly. Price is the target. Give the model [500, 1] and ask it to predict 6.",
  ][n];
}
for (let j = 0; j < 3; j++)
  window["task" + j] = (n) =>
    ($("answer" + j).textContent =
      j === n
        ? [
            "Yes. Rent is a number.",
            "Yes. We have two named categories.",
            "Yes. There is no answer sheet.",
          ][j]
        : "Try again. " +
          [
            "Rent could be 50,000.",
            "We know the possible labels.",
            "Nobody supplied categories.",
          ][j]);
function split(n) {
  $("visual").innerHTML = table(
    ["Homes", "Use", "Price · M"],
    [
      ["A–D", "Train", "6, 8, 11, 15"],
      ["E–F", "Validate", n ? "13, 14" : "Hidden"],
      ["G–H", "Test", "Sealed"],
    ],
  );
  $("controls").innerHTML = buttons(
    [["Check on E and F", "What about G and H?", "Start over"][n]],
    "advance",
  );
  $("out").textContent = [
    "Learn from A–D first. Try the earlier rate of 1 million per 100 sq ft on E and F.",
    "E is 1,200 sq ft. We guessed 12 and missed by 1. F is 1,400 sq ft. Our guess of 14 was exact.",
    "Keep G and H closed while choosing a rule. Once you choose, the app will check them.",
  ][n];
  selected = n;
}
function advance() {
  split((selected + 1) % 3);
}
function baseline() {
  const g = +$("fixed").value;
  $("fixedV").value = g;
  const e = validation.map(([, y]) => Math.abs(g - y));
  $("visual").innerHTML = table(
    ["Home", "Guess", "Actual", "Miss"],
    validation.map(([, y], j) => [["E", "F"][j], g, y, e[j]]),
  );
  $("out").innerHTML =
    `(${e[0]} + ${e[1]}) ÷ 2 = <b>${mean(e)} million MAE</b>. ${g === 9.5 ? "This is our training median." : "You just tried a different constant. Picking one after seeing E and F uses validation information."}`;
  $("code").textContent = `from statistics import median
# Learn from A–D only.
baseline = median([6, 8, 11, 15])
guess = ${g === 9.5 ? "baseline" : g}
# abs turns a negative difference positive.
print((abs(guess - 13) + abs(guess - 14)) / 2)`;
}
function audit(n) {
  $("out").textContent = n
    ? "13 ÷ 1,200 × 1,200 = 13. A perfect reconstruction! On the new home the first number is missing, so the trick fails."
    : "You can measure 1,200 sq ft today. A rate learned from other homes can turn that measurement into a guess.";
}
function pick(j) {
  selected = j;
  draw();
}
function learn(j) {
  for (let k = 0; k < [1, 10, 100][j]; k++) step();
  draw();
}
function draw() {
  const local = i - foundations.length;
  const size = local === 1 ? train[selected][0] : 1200;
  const guess = price(size);
  const top = Math.max(20, Math.ceil(price(1600) / 5) * 5);
  const X = (s) => 53 + s * 0.29,
    Y = (y) => 252 - (211 * y) / top;
  const line = (x, y, u, v, color = "edge", w = 1, d = "") =>
    `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="var(--${color})" stroke-width="${w}" stroke-dasharray="${d}"/>`;
  const dot = (x, y, color, r) =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--${color})" stroke="var(--paper)" stroke-width="2"/>`;
  let svg =
    '<svg role="img" aria-label="Price in millions against size in square feet" viewBox="0 0 550 312" fill="var(--sub)" font-size="15"><text x="12" y="18">Million PKR</text>';
  for (let y = 0; y <= top; y += 5)
    svg +=
      line(53, Y(y), 518, Y(y)) +
      `<text x="40" y="${Y(y) + 5}" text-anchor="end">${y}</text>`;
  for (let s = 0; s <= 1600; s += 400)
    svg +=
      line(X(s), 41, X(s), 252) +
      `<text x="${X(s)}" y="274" text-anchor="middle">${s}</text>`;
  svg +=
    '<text x="286" y="304" text-anchor="middle">Size in square feet</text>';
  if (b < 0)
    svg +=
      '<defs><clipPath id="bounds"><rect x="53" y="41" width="465" height="211"/></clipPath></defs><g clip-path="url(#bounds)">';
  if (local <= 1)
    svg += line(X(size), 252, X(size), Y(guess), "orange", 2, "5 4");
  svg += line(X(0), Y(b), X(1600), Y(price(1600)), "violet", 4);
  for (const [s, y] of train) {
    if (local !== 0)
      svg += line(X(s), Y(y), X(s), Y(price(s)), "orange", 3, "4 2");
    svg += dot(X(s), Y(y), "green", 8);
  }
  if (local <= 1) svg += dot(X(size), Y(guess), "orange", 6);
  if (b < 0) svg += "</g>";
  $("visual").innerHTML =
    svg +
    '</svg><div class="legend"><b style="color:var(--green)">● Known price</b>　<em>━ Line</em>　<b style="color:var(--orange)">' +
    (local <= 1 ? "● Guess" : "┊ Error") +
    "</b></div>";
  const e = errors(),
    a = mean(e.map((v, j) => (2 * v * train[j][0]) / 1000)),
    d = 2 * mean(e);
  if (local === 1)
    document
      .querySelectorAll("#controls button")
      .forEach((btn, j) => btn.classList.toggle("active", j === selected));
  if (local < 3) {
    $("slopeV").value = fmt(m);
    $("offsetV").value = fmt(b);
  }
  if (local === 3)
    $("gradient").innerHTML = table(
      ["Home", "Error", "Twice error", "× size"],
      e
        .map((v, j) => [
          "ABCD"[j],
          fmt(v),
          fmt(2 * v),
          fmt((2 * v * train[j][0]) / 1000),
        ])
        .concat([["Mean", "", fmt(d), fmt(a)]]),
    );
  const formulas = [
    `${m} × 1.2 + (${b}) = <b>${fmt(guess)} million PKR</b>.`,
    `Home ${"ABCD"[selected]} · ${size} sq ft<br>${fmt(guess)} − ${train[selected][1]} = <b>${fmt(e[selected])} million</b>. ${Math.abs(e[selected]) < 1e-8 ? "Exact match." : e[selected] < 0 ? "Too low." : "Too high."}`,
    `(${e.map((v) => fmt(v * v)).join(" + ")}) ÷ 4 = <b>${fmt(loss())} MSE</b><br>Home A contributes (${fmt(e[0])})² = ${fmt(e[0] * e[0])}.`,
    `<b>${count} steps · MSE ${loss().toFixed(4)}</b> (started at ${fmt(initialLoss)})<br>Line ≈ ${fmt(m)} × size in thousands + ${fmt(b)}<br>Next slope ≈ ${fmt(m)} − 0.2 × (${fmt(a)}) = ${fmt(m - 0.2 * a)}<br>Next intercept ≈ ${fmt(b)} − 0.2 × (${fmt(d)}) = ${fmt(b - 0.2 * d)}`,
  ];
  $("out").innerHTML =
    formulas[local] +
    (guess < 0 || b < 0
      ? " The graph hides negative prices. A straight line can make impossible guesses for small sizes."
      : "");
  $("code").textContent =
    `# Prices in millions, sizes in thousands
m, b = ${m}, ${b}
` +
    (local < 2
      ? `guess = m * (${size} / 1000) + b
print(guess)` +
        (local === 1
          ? `
# Compare with the recorded price.
print(guess - ${train[selected][1]})`
          : "")
      : `import numpy as np
x = np.array([0.5, 0.8, 1, 1.5])
y = np.array([6, 8, 11, 15])
errors = m * x + b - y
# ** 2 squares each miss. mean averages.
print(np.mean(errors ** 2))` +
        (local === 3
          ? `
# Squaring gives each error a gradient of
# twice its value. Slope also depends on x.
m -= 0.2 * np.mean(2 * errors * x)
b -= 0.2 * np.mean(2 * errors)
print(m, b)`
          : ""));
}
function compare(j) {
  const rules = [
    () => 9.5,
    (s) =>
      train.reduce((best, row) =>
        Math.abs(row[0] - s) < Math.abs(best[0] - s) ? row : best,
      )[1],
    price,
  ];
  const fn = rules[j];
  $("visual").innerHTML = table(
    ["Rule", "Training", "Validation"],
    [
      ...["Median", "Memorise", "Line"].map((name, k) => [
        name,
        fmt(mae(train, rules[k])),
        fmt(mae(validation, rules[k])),
      ]),
    ],
  );
  $("visual").querySelectorAll("tbody tr")[j].className = "highlight";
  $("out").innerHTML =
    `For E and F this rule guesses <b>${fmt(fn(1200))} and ${fmt(fn(1400))}</b>. Actual prices are 13 and 14. ${["Underfitting. One fixed guess ignores the fact that larger homes usually cost more here.", "A warning sign of overfitting. Copying the closest training home gets every practice price right. For E it copies 11 million, but the real price is 13.", "The line misses some practice prices but has the smallest validation error here. This is a sign it generalizes, meaning it can use what it learned on new homes. Two examples are very little evidence."][j]}`;
  $("code").textContent = `# Line after 500 training steps
m, b = ${m}, ${b}
# Average the two absolute misses
print((abs(m * 1.2 + b - 13)
       + abs(m * 1.4 + b - 14)) / 2)`;
}
$("theme").onclick = () => document.body.classList.toggle("dark");
$("reset").onclick = () => render(true);
window.onhashchange = () => {
  render();
  window.scrollTo(0, 0);
};
render();
