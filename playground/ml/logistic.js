// Same grouped training counts and validation cases as Chapter 03's homes.csv.
const logistic = (() => {
  const lessons = [
    [
      "Labels",
      "Will this home fit our budget?",
      "PlotPrice answered <b>“How much?”</b> Now imagine a seller has shared only the floor area. Before calling, you want to know how likely the asking price is to be at most <b>PKR 20 million</b> (2 crore).",
      "When the price is known, simply compare it with 20. For past homes this gives us a <b>label</b>, the recorded answer. We write Yes as 1 and No as 0. Predicting one of two labels is called <b>binary classification</b>.",
      "Practise labelling four past homes of the same size. Exactly 20 million counts as Yes. How many fit?",
      "1,200 sq ft · four past listings",
      "Make labels from old prices",
    ],
    [
      "Line",
      "Can a chance be 109%?",
      "You could use PlotPrice to guess a price and check it against 20. That gives one decision. It still leaves the question <b>“How likely is Yes?”</b>",
      "Try Chapter 2’s straight line again, this time fitting the zeros and ones. Each green dot shows the fraction of four homes that fit at that size. A chance must stay between 0% and 100%. The straight line can keep going.",
      "Drag from 600 to 1,800 sq ft. Find both impossible predictions. Notice that the line was fitted to labels, not prices.",
      "Linear regression on 0 and 1",
      "Read the fitted straight line",
    ],
    [
      "Curve",
      "How do we stay between 0 and 1?",
      "<b>Logistic regression</b> first calculates a score with a straight line. A smooth S-shaped rule called the <b>sigmoid</b> turns that score into a probability. Zero becomes 50%. Positive scores give more than 50%, negative ones give less.",
      "Our example counts size in 200 sq ft steps from 1,200. Smaller homes tend to fit more often here, so the fitted score drops as size grows. The orange point shows the estimated chance for your home.",
      "Compare both models at the same size. Try 1,200 and then 1,000. A probability describes uncertainty. Even a likely Yes can turn out to be No.",
      "Same homes · two models",
      "Convert a score into a chance",
    ],
    [
      "Fit",
      "How did the curve learn?",
      "Start with a flat 50% guess for every size. At 600 sq ft all four homes fit. At 1,800 none did. Which end of the curve should rise?",
      "In Chapter 2 we squared misses. Here <b>log loss</b> gives a larger penalty when the model confidently predicts the wrong outcome. A Yes given 1% costs much more than a Yes given 49%. We adjust the score to reduce that penalty.",
      "Take one training step. Watch the curve tilt. Then finish training and check how the average penalty changed.",
      "Train on 28 past homes",
      "Measure the penalty for a Yes",
    ],
    [
      "Cutoff",
      "Would you make the call?",
      "A probability is an estimate. A <b>threshold</b> is your rule for acting on it. Shortlist a home when its estimated chance is at least the threshold.",
      "If calls are cheap, a lower cutoff helps you explore more listings. If you only have time for a few calls, a higher cutoff narrows the list. Changing the cutoff leaves the model’s estimate alone.",
      "Try 1,100 sq ft. Move the cutoff from 50% to 80%. Which number stayed the same?",
      "One listing · your decision",
      "Turn a probability into a decision",
    ],
    [
      "Project",
      "Which mistakes can you live with?",
      "On eight validation homes, a <b>false alarm</b> is a call about a home over budget. A <b>miss</b> is an affordable home you skipped. A rule can make fewer mistakes of one kind while making more of the other.",
      "In <b>BudgetCheck</b> you’ll choose a cutoff on these eight homes, then check it once on eight unseen homes. Only size goes into the model. Price is for checking the answers.",
      "Try 30%, 50% and 80%. If missing a home matters most, which would you choose? Open the lab to build your shortlist and export the results.",
      "BudgetCheck · validation",
      "Count false alarms and misses",
    ],
  ];
  const counts = [4, 4, 3, 2, 1, 0, 0];
  const cases = [
    [700, 13],
    [900, 17],
    [1000, 21],
    [1100, 19],
    [1200, 22],
    [1300, 20],
    [1400, 25],
    [1700, 29],
  ];
  const x = (s) => (s - 1200) / 200;
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  // Symmetric pairs make the intercept zero. Match sklearn's default L2 penalty.
  function update(w) {
    let gradient = w;
    counts.forEach((yes, j) => {
      const t = j - 3;
      gradient += (4 * sigmoid(w * t) - yes) * t;
    });
    return w - 0.05 * gradient;
  }
  function penalty(w) {
    return (
      -counts.reduce((sum, n, j) => {
        let p = sigmoid(w * (j - 3));
        return sum + n * Math.log(p) + (4 - n) * Math.log(1 - p);
      }, 0) / 28
    );
  }
  let fitted = 0;
  for (let k = 0; k < 100; k++) fitted = update(fitted);
  const probability = (s) => sigmoid(fitted * x(s));
  const linear = (s) => 0.5 - (11 / 56) * x(s);
  const pct = (p) => (100 * p).toFixed(1) + "%";
  let size = 600,
    cutoff = 50;
  function graph(w, showLine, showCurve, point) {
    const X = (s) => 52 + (s - 600) * 0.345,
      Y = (p) => 240 - 180 * p;
    const curve = (fn, color, dashed) =>
      `<polyline fill="none" stroke="var(--${color})" stroke-width="3.5" stroke-dasharray="${dashed ? "8 5" : "none"}" points="${Array.from(
        { length: 121 },
        (_, k) => {
          let s = 600 + k * 10;
          return X(s) + "," + Y(fn(s));
        },
      ).join(" ")}"/>`;
    let svg =
      '<svg viewBox="0 0 510 302" role="img" aria-label="Share within budget by size" fill="var(--sub)" font-size="15"><rect x="52" y="60" width="414" height="180" fill="var(--soft)"/>';
    for (let p of [0, 0.25, 0.5, 0.75, 1])
      svg += `<path d="M52 ${Y(p)}h414" stroke="var(--edge)"/><text x="45" y="${Y(p) + 5}" text-anchor="end">${p * 100}%</text>`;
    for (let s = 600; s <= 1800; s += 200)
      svg += `<text x="${X(s)}" y="278" text-anchor="middle">${s}</text>`;
    if (showLine) svg += curve(linear, "sub", true);
    if (showCurve) svg += curve((s) => sigmoid(w * x(s)), "violet", false);
    counts.forEach(
      (n, j) =>
        (svg += `<circle cx="${X(600 + 200 * j)}" cy="${Y(n / 4)}" r="6" fill="var(--green)" stroke="var(--paper)" stroke-width="2"/>`),
    );
    if (point) {
      const y = Y(showCurve ? sigmoid(w * x(size)) : linear(size));
      svg += `<path d="M${X(size)} 262 V${y}" stroke="var(--orange)" stroke-width="2" stroke-dasharray="4 4"/><circle cx="${X(size)}" cy="${y}" r="7" fill="var(--orange)" stroke="var(--paper)" stroke-width="2"/>`;
    }
    $("visual").innerHTML =
      svg +
      '<text x="258" y="300" text-anchor="middle">Size in square feet</text></svg><div class="legend"><b style="color:var(--green)">● Observed share</b> ' +
      (showLine ? " ┄ Linear " : "") +
      (showCurve ? " <em>━ Logistic</em> " : "") +
      (point ? '<b style="color:var(--orange)">● Estimate</b>' : "") +
      "</div>";
  }
  function open(n, reset) {
    if (reset) {
      size = n === 4 ? 1100 : 600;
      cutoff = 50;
    }
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    if (n === 0) {
      const prices = [17, 20, 22, 24];
      let labels = [];
      code.textContent = `# Use prices to label past examples only.
for price in [17, 20, 22, 24]:
    print(int(price <= 20))  # True becomes 1`;
      function quiz() {
        v.innerHTML = table(
          ["Home", "Million PKR", "Within budget?"],
          prices.map((p, j) => ["ABCD"[j], p, labels[j] ?? "—"]),
        );
        if (labels.length === 4) {
          c.innerHTML = "";
          o.innerHTML =
            "<b>2 out of 4 = 50%.</b> Same size, different answers. A new 1,200 sq ft home could go either way.";
          return;
        }
        o.textContent =
          "Home " +
          "ABCD"[labels.length] +
          " costs " +
          prices[labels.length] +
          " million. Does it fit?";
        c.innerHTML =
          '<div class="row"><button>Yes · 1</button><button>No · 0</button></div>';
        c.querySelectorAll("button").forEach(
          (btn, j) =>
            (btn.onclick = () => {
              if (prices[labels.length] <= 20 === (j === 0)) {
                labels.push(j ? "No · 0" : "Yes · 1");
                quiz();
              } else o.textContent = "Try again. A price of 20 or less fits.";
            }),
        );
      }
      quiz();
      return;
    }
    if (n === 2) {
      $("story").insertAdjacentHTML(
        "beforeend",
        `<details><summary>Why is it called regression?</summary><p>The model learns a numerical score from size. The sigmoid turns the score into a number between 0 and 1. Picking a cutoff for that number gives us a class, Yes or No.</p><p>The sigmoid formula is 1 ÷ (1 + exp(−score)). Here exp means raising a number called e (about 2.718) to a power. At a score of zero, exp(0) is 1. So 1 ÷ (1 + 1) = 0.5.</p><div id="math"></div></details>`,
      );
    }
    if (n === 3) {
      $("story").insertAdjacentHTML(
        "beforeend",
        `<details><summary>How does one training step work?</summary><p>Reuse the downhill steps from Chapter 2. For each home, subtract its label from its estimated probability. At 600 sq ft, the first error is 0.5 − 1 = −0.5. Its size is −3 steps from 1,200, so it contributes (−0.5) × (−3) = 1.5 to the slope adjustment.</p><p>All 28 contributions total 22 at the start. With a learning rate of 0.05, the new slope is 0 − 0.05 × 22 = −1.1. The negative slope makes smaller homes more likely to fit.</p><p>Later steps also add the current slope to the total before updating. This gently discourages extreme slopes, called regularization. The display reports average log loss alone. The examples balance exactly around 1,200, so the intercept stays zero.</p></details>`,
      );

      let w = 0,
        steps = 0;
      c.innerHTML =
        '<div class="row"><button>1 step</button><button class="primary">Finish training</button></div>';
      function fit(k) {
        while (k-- > 0 && steps < 100) {
          w = update(w);
          steps++;
        }
        graph(w, false, true, false);
        const p = sigmoid(w * x(600));
        o.innerHTML = `<b>${steps} steps · Average log loss ${penalty(w).toFixed(3)}</b> (started at 0.693)<br>600 sq ft → ${pct(p)} · 1,800 sq ft → ${pct(1 - p)}<br>Score = ${fmt(w)} × size steps`;
        code.textContent = `from math import log
# Chance for a 600 sq ft home at this step
p = ${p}
# A Yes gets a smaller penalty as p rises.
print(-log(p))
# Try p = 0.01 and then p = 0.49.`;
        c.querySelectorAll("button").forEach((btn, j) => {
          btn.disabled = steps === 100;
          btn.onclick = () => fit(j ? 100 : 1);
        });
      }
      fit(0);
      return;
    }
    if (n === 5)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day1/03_logistic_regression/README.md">Open BudgetCheck lab ↗</a>',
      );
    c.innerHTML =
      (n !== 5
        ? slider("area", "Floor area · sq ft", 600, 1800, size, 50)
        : "") +
      (n >= 4
        ? slider("cut", "Shortlist threshold · %", 10, 90, cutoff, 5)
        : "");
    c.oninput = () => {
      if (n !== 5) {
        size = +$("area").value;
        $("areaV").value = size;
      }
      if (n >= 4) {
        cutoff = +$("cut").value;
        $("cutV").value = cutoff;
      }
      const p = probability(size),
        line = linear(size);
      const python = `from math import exp
# One step is 200 sq ft above 1,200.
steps = (${size} - 1200) / 200
# Weight fitted on 28 examples
score = ${fitted} * steps
# exp raises the number e to a power.
p = 1 / (1 + exp(-score))
print(p)`;
      if (n <= 2) {
        graph(fitted, true, n === 2, true);
        if (n === 2)
          $("math").textContent =
            `For your home, 1 ÷ (1 + ${Math.exp(-fitted * x(size)).toFixed(3)}) ≈ ${pct(p)}.`;
        o.innerHTML =
          n === 1
            ? `Straight line → <b>${pct(line)}</b>. ${line > 1 ? "Above 100%!" : line < 0 ? "Below 0%!" : "Inside the range here. Try the ends."}`
            : `Size steps = (${size} − 1,200) ÷ 200 = ${x(size)}<br>Score ≈ −1.299 × ${x(size)} = ${fmt(fitted * x(size))}<br><b>Logistic ${pct(p)}</b> · Linear ${pct(line)}`;
        code.textContent =
          n === 1
            ? `# A line fitted to the 28 labels
steps = (${size} - 1200) / 200
guess = 0.5 - (11 / 56) * steps
print(100 * guess, "%")`
            : python;
      } else if (n === 4) {
        const yes = p >= cutoff / 100;
        v.innerHTML = `<div class="decision"><small>CHANCE OF FITTING THE BUDGET</small><h1>${pct(p)}</h1><div class="meter"><div style="width:${p * 100}%"></div><span style="left:${cutoff}%"></span></div><p><em>━ Model estimate</em>　<b>│ Cutoff ${cutoff}%</b></p></div>`;
        o.innerHTML = `<b>${yes ? "Shortlist" : "Skip"}</b> · ${pct(p)} ${yes ? "≥" : "<"} ${cutoff}%. The seller’s actual price is still unknown.`;
        code.textContent =
          python +
          `\n# Equality counts as a Yes.
print("Shortlist" if p >= ${cutoff}/100 else "Skip")`;
      } else {
        let alarms = 0,
          misses = 0;
        const rows = cases.map(([s, y]) => {
          const yes = probability(s) >= cutoff / 100,
            actual = y <= 20;
          if (yes && !actual) alarms++;
          if (!yes && actual) misses++;
          return [
            s,
            pct(probability(s)),
            yes ? "Call" : "Skip",
            actual ? "Yes" : "No",
            yes === actual ? "✓" : yes ? "False alarm" : "Miss",
          ];
        });
        v.innerHTML =
          '<div class="audit">' +
          table(["Sq ft", "Chance", "Plan", "Fits?", "Result"], rows) +
          "</div>";
        o.innerHTML = `<b>${alarms} false alarms · ${misses} misses</b><br>${8 - alarms - misses} of 8 correct. ${cases.filter(([s]) => probability(s) >= cutoff / 100).length} calls planned.`;
        code.textContent = `# Estimated chances and known answers
chances = [${cases.map(([s]) => probability(s).toFixed(6)).join(", ")}]
answers = [1, 1, 0, 1, 0, 1, 0, 0]
alarms = misses = 0
for p, actual in zip(chances, answers):
    call = p >= ${cutoff} / 100
    if call and actual == 0:
        alarms += 1
    if not call and actual == 1:
        misses += 1
print(alarms, misses)`;
      }
    };
    c.oninput();
  }
  return { lessons, open, counts, cases, probability };
})();
