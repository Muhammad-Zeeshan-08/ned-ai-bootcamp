const inspection = (() => {
  const lessons = [
    [
      "Repeat",
      "Why did my friend get a different result?",
      "You and a friend test the same model. You check homes A and B. Your friend checks C and D. The model misses by 1, 1, 3 and 5 million PKR respectively. Who gets the smaller average miss?",
      "<b>Reproducibility</b> means another person can repeat your experiment. A <b>seed</b> is a starting number for a repeatable shuffle. Keep the data, row order, code, settings and package versions too.",
      "Replay seed 7, try seed 12, then go back to 7. Only the first two shuffled homes count. These are recorded Python shuffles. Never pick a seed just for a flattering score.",
      "Two homes per check · million PKR",
      "Replay a seeded check",
    ],
    [
      "Importance",
      "Which clue does a model rely on?",
      "Try a tiny pricing rule. Start at 10 million PKR. Add 6 for a large flat and 2 for Clifton. Each actual price is 1 above the original estimate, so the <b>mean absolute error (MAE)</b> is 1.",
      "<b>Permutation importance</b> measures how much the average miss increases when we shuffle one clue across homes. Keep the actual answers and the model fixed. A bigger increase suggests more reliance on that clue.",
      "Swap sizes, then swap areas. Compare the extra error. In the lab we average many shuffles. Related clues can stand in for each other, and importance cannot prove what causes a price.",
      "Four homes · C = Clifton · G = Gulshan",
      "Shuffle a single column",
    ],
    [
      "Bias",
      "Whose mistakes disappear in the average?",
      "Imagine a test set with ten flats. For this example every Clifton estimate misses by 1 million PKR and every Gulshan estimate misses by 5. How good will the model look if almost all the examples come from Clifton?",
      "<b>Bias</b> can arise when the examples we collect leave parts of the population poorly represented. <b>Fairness</b> asks who bears the costs of mistakes and whether those differences are justified. Start by checking each group’s size and error.",
      "Change the mix without improving a single estimate. A gap is a reason to investigate. Check comparable homes and collect more examples before drawing conclusions.",
      "Ten fictional homes · average miss in millions",
      "Check group sizes and errors",
    ],
    [
      "Data drift",
      "What if different homes arrive?",
      "During training, 2 of every 10 listings were large. This month a new agency starts sending bigger homes. We can count their sizes as soon as the requests arrive.",
      "<b>Data drift</b> means the distribution of inputs changes. Here we track the share at least 1,200 sq ft. Other checks could track neighbourhoods or missing fields. One small batch is only a signal.",
      "Change the number of large homes. We have no final sale prices yet. Can we tell whether the predictions got worse?",
      "Input monitor · ten homes per batch",
      "Compare two input batches",
    ],
    [
      "Performance",
      "Did our estimates get worse?",
      "Now follow three identical listings through two months. The model still predicts 15, 20 and 25 million PKR. Last month their actual prices were 16, 21 and 26. The average miss was 1.",
      "<b>Performance drift</b> means prediction quality changes over time. For this model we compare MAE on comparable batches. To measure today’s error, we need today’s actual answers.",
      "Simulate a price rise, then reveal the actual prices. Notice the inputs stayed the same. An increase in error can happen even when the size mix looks stable.",
      "Delayed answers · million PKR",
      "Measure the change in MAE",
    ],
    [
      "Diagnose",
      "Which alarm should we investigate?",
      "Start with 20% large homes and an MAE of 1 million PKR. Each button opens a different month. Look at the input mix first, then look for the actual prices.",
      "Changes in the mix and in the errors can happen separately or together. Check data quality and recent examples before retraining. If the answers are missing, report the uncertainty.",
      "Pick a month. Predict what changed before revealing the diagnosis. We use exact differences for this exercise. A real monitor needs enough observations and a meaningful threshold.",
      "Two signals · input mix and quality",
      "Separate the two signals",
    ],
    [
      "Model card",
      "What should the next person know?",
      "A <b>model card</b> is a short guide to a model. It describes its purpose, evidence, limits and when to stop using it. Imagine someone finds our classroom model and wants to set a real asking price.",
      "Return to the ten-home example with nine Clifton flats. Would the average error alone tell that person enough? Include group counts and a warning about the single Gulshan example. Leave out private addresses and owner names.",
      "Build the card one section at a time. Then open Model Inspector to audit the actual Chapter 11 recipe and download a card based on twelve new homes.",
      "Mini model card · fictional exercise",
      "Write the complete card",
    ],
  ];
  const box = (label, value, lit = true) =>
    `<div class="pipeBox ${lit ? "lit" : ""}"><span>${label}</span><b>${value}</b></div>`;
  const bar = (name, x, max, suffix = "", green = false) =>
    `<div class="auditStat"><span>${name}</span><b>${x}${suffix}</b></div><div class="auditTrack"><i style="width:${(100 * x) / max}%;background:var(--${green ? "green" : "violet"})"></i></div>`;
  function open(n) {
    const v = $("visual"),
      c = $("controls"),
      out = $("out"),
      code = $("code");
    function select(names, paint) {
      c.innerHTML =
        '<div class="row">' +
        names.map((t) => `<button>${t}</button>`).join("") +
        "</div>";
      const buttons = [...c.querySelectorAll("button")];
      function draw(i) {
        buttons.forEach((b, j) => {
          b.classList.toggle("active", i === j);
          b.setAttribute("aria-pressed", i === j);
        });
        paint(i);
      }
      buttons.forEach((b, i) => (b.onclick = () => draw(i)));
      draw(0);
    }
    function range(label, min, max, start, paint, extra = "") {
      c.innerHTML = slider("auditInput", label, min, max, start) + extra;
      const update = () => {
        const x = +$("auditInput").value;
        $("auditInputV").textContent = x;
        paint(x);
      };
      c.oninput = update;
      update();
    }
    if (n === 0) {
      let runs = 0;
      select(["Run seed 7", "Run seed 12", "Run seed 23"], (j) => {
        const seed = [7, 12, 23][j],
          order = ["CABD", "DBCA", "CADB"][j],
          errors = { A: 1, B: 1, C: 3, D: 5 };
        const [a, b] = order,
          avg = (errors[a] + errors[b]) / 2;
        v.innerHTML =
          box(
            "Run " + ++runs + " · seed " + seed,
            order.split("").join(" → "),
          ) +
          table(
            ["Home", "Miss", "Use"],
            [...order].map((id, i) => [
              id,
              errors[id],
              i < 2 ? "Check" : "Set aside",
            ]),
          ) +
          box(
            "Average miss",
            `(${errors[a]} + ${errors[b]}) ÷ 2 = ${avg} million PKR`,
          );
        out.textContent =
          "Same model, same four errors. The two checked homes determine this score.";
        code.textContent = `import random

# These are known misses for four homes.
miss = {"A": 1, "B": 1, "C": 3, "D": 5}
order = random.Random(${seed}).sample(list(miss), 4)
print(order)
# Check just the first two homes.
print(sum(miss[h] for h in order[:2]) / 2)`;
      });
    } else if (n === 1) {
      select(["Original", "Swap sizes", "Swap areas"], (j) => {
        const rows = [11, 13, 17, 19].map((price, i) => {
          const big = Number(i >= 2) ^ (j === 1 ? 1 : 0),
            clifton = (i % 2) ^ (j === 2 ? 1 : 0),
            guess = 10 + 6 * big + 2 * clifton;
          return [
            big ? "Large" : "Small",
            clifton ? "C" : "G",
            price,
            guess,
            Math.abs(price - guess),
          ];
        });
        const mae = rows.reduce((s, r) => s + r[4], 0) / 4;
        v.innerHTML =
          table(["Size", "Area", "Actual", "Guess", "Miss"], rows) +
          bar("Original MAE", 1, 6, " M", true) +
          bar("Current MAE", mae, 6, " M");
        out.textContent =
          `Extra error = ${mae} − 1 = ${mae - 1} million PKR. ` +
          (j
            ? "The answers stayed in place."
            : "Now break one clue at a time.");
        code.textContent = `# 1 means large for size, Clifton for area.
size = [0, 0, 1, 1]
area = [0, 1, 0, 1]
actual = [11, 13, 17, 19]
${["# Start with the original rows.", "size.reverse()  # Swap large and small.", "area.reverse()  # Swap C and G."][j]}
guess = [10 + 6*s + 2*a for s, a in zip(size, area)]
mae = sum(abs(y-p) for y, p in zip(actual, guess)) / 4
print(mae, "extra error", mae - 1)`;
      });
    } else if (n === 2) {
      range("Clifton homes out of 10", 1, 9, 9, (x) => {
        const avg = (x + 5 * (10 - x)) / 10;
        v.innerHTML =
          bar("Clifton · " + x + " homes", 1, 5, " M", true) +
          bar("Gulshan · " + (10 - x) + " homes", 5, 5, " M") +
          box("Overall MAE", `(${x} × 1 + ${10 - x} × 5) ÷ 10 = ${avg} M`);
        out.textContent =
          "The gap remains 4 million PKR. The overall average gives more weight to the larger group.";
        code.textContent = `from statistics import mean

# Repeat each group's example miss for each home.
clifton = [1] * ${x}
gulshan = [5] * ${10 - x}
for group in [clifton, gulshan, clifton + gulshan]:
    print(len(group), "homes, MAE", mean(group))`;
      });
    } else if (n === 3) {
      range("Large homes now", 0, 10, 7, (x) => {
        v.innerHTML =
          bar("Training · 2 of 10", 20, 100, "%", true) +
          bar("Now · " + x + " of 10", 10 * x, 100, "%") +
          box("Today’s MAE", "Unknown · waiting for prices", false);
        out.textContent =
          x === 2
            ? "The large-home share matches. Other inputs could still differ."
            : `The share moved by ${Math.abs(10 * x - 20)} percentage points. Check how the listings were collected.`;
        code.textContent = `# Two sizes keep the comparison simple.
before = [1400]*2 + [900]*8
now = [1400]*${x} + [900]*${10 - x}
for sizes in [before, now]:
    print(100 * sum(s >= 1200 for s in sizes) / len(sizes), "% large")`;
      });
    } else if (n === 4) {
      let visible = false;
      function paint(x) {
        v.innerHTML =
          table(
            ["Home", "Guess", "Actual", "Miss"],
            [15, 20, 25].map((p, i) => [
              i + 1,
              p,
              visible ? p + 1 + x : "?",
              visible ? 1 + x : "?",
            ]),
          ) +
          bar("Previous MAE", 1, 9, " M", true) +
          (visible
            ? bar("Current MAE", 1 + x, 9, " M")
            : box("Current MAE", "Waiting for answers", false));
        out.textContent = visible
          ? x
            ? "The average miss grew by " +
              x +
              " million PKR with exactly the same inputs."
            : "The errors stayed the same. Try increasing the price rise."
          : "We can see estimates now. Accuracy remains unknown until the sale prices arrive.";
        code.textContent = `from statistics import mean

guess = [15, 20, 25]
last = [16, 21, 26]
# Simulate the actual prices arriving later.
now = [price + ${x} for price in last]
for actual in [last, now]:
    print(mean(abs(y-p) for y, p in zip(actual, guess)))`;
      }
      range(
        "Price rise · million PKR",
        0,
        8,
        4,
        paint,
        '<button id="reveal">Reveal actual prices</button>',
      );
      $("reveal").onclick = () => {
        visible = !visible;
        $("reveal").textContent = visible
          ? "Hide prices"
          : "Reveal actual prices";
        paint(+$("auditInput").value);
      };
    } else if (n === 5) {
      select(["April", "May", "June", "July"], (j) => {
        const pct = [70, 20, 70, 70][j],
          mae = [1, 5, 5, null][j];
        v.innerHTML =
          table(
            ["Signal", "Before", "Now"],
            [
              ["Large homes", "20%", pct + "%"],
              ["MAE (M)", 1, mae ?? "Unknown"],
            ],
          ) + '<button id="diagnose">Reveal diagnosis</button>';
        out.textContent =
          "Did the mix change? Do we have enough information to compare errors?";
        $("diagnose").onclick = () => {
          out.textContent = [
            "Data drift only in these signals. The mix changed while MAE stayed at 1.",
            "Performance drift. The mix stayed at 20% but MAE rose to 5.",
            "Both signals changed. We still need to investigate the cause.",
            "Data drift is visible. Performance remains unknown until actual prices arrive.",
          ][j];
        };
        code.textContent = `# None marks an unavailable measurement.
large_pct, mae = ${pct}, ${mae ?? "None"}
print("Mix changed?", large_pct != 20)
if mae is None:
    print("Wait for prices")
else:
    print("MAE changed?", mae != 1)`;
      });
    } else {
      const fields = [
        ["Purpose", "Practise checking a fictional price model."],
        ["Evidence", "10 homes · MAE 1.4 million PKR."],
        ["Coverage", "Clifton 9 · MAE 1 M. Gulshan 1 · MAE 5 M."],
        ["Limits", "Too few examples for real valuations or fairness claims."],
        [
          "Next check",
          "Collect more Gulshan examples and compare errors again.",
        ],
      ];
      let count = 1;
      c.innerHTML = '<button id="addSection" class="primary"></button>';
      function draw() {
        v.innerHTML =
          '<div class="auditCards">' +
          fields
            .slice(0, count)
            .map((pair) => box(...pair))
            .join("") +
          "</div>";
        $("addSection").textContent =
          count === fields.length
            ? "Build again ↺"
            : "Add " + fields[count][0].toLowerCase();
        out.textContent = [
          "Who will use this? What evidence supports it?",
          "Which groups contributed to that average?",
          "Can one example represent a whole neighbourhood?",
          "What should the team check next?",
          "Ready to audit the fitted model. Use the lab below the explanation.",
        ][count - 1];
      }
      $("addSection").onclick = () => {
        count = (count % fields.length) + 1;
        draw();
      };
      draw();
      code.textContent = `# Keep the evidence beside the limitations.
sections = ${JSON.stringify(fields)}
for heading, text in sections:
    print("##", heading)
    print(text)`;
      $("story").insertAdjacentHTML(
        "beforeend",
        '<p><a href="../../week3/day2/12_model_inspector/README.md">Build Model Inspector ↗</a></p>',
      );
    }
  }
  return { lessons, open };
})();
