// Reuse the earlier chapters' data and training logic offline.
const evaluation = (() => {
  const lessons = [
    [
      "Accuracy",
      "Would you trust a 90% score?",
      "You can afford two of these twenty homes. A search tool tells you to <b>skip every single one</b>. It gets 18 decisions right. Would you keep using it?",
      "<b>Accuracy</b> counts every correct call and every correct skip, divided by all decisions. When one answer is much more common, called <b>class imbalance</b>, even a rule that always picks that answer can look impressive.",
      "Switch to a shortlist that finds both homes but makes three unnecessary calls. Watch what happens to accuracy.",
      "Twenty homes · two affordable",
      "Count correct decisions",
    ],
    [
      "Matrix",
      "Where did each decision go?",
      "Back to BudgetCheck’s eight validation homes. Four fit the PKR 20 million budget. We predict <b>Yes</b> by calling and <b>No</b> by skipping. Check each prediction against the actual price.",
      "A <b>confusion matrix</b> is a table of four counts. Read across a row for what was actually true. Read down a column for what we predicted. True means correct, false means wrong. Positive means Call, negative means Skip.",
      "Select any box to see the homes behind it. Then change one decision. Which count goes down and which goes up?",
      "Sort eight decisions",
      "Count the four outcomes",
    ],
    [
      "Precision",
      "Were the calls worthwhile?",
      "Suppose you only have a few minutes to call sellers. <b>Precision</b> asks, “Of the homes we called about, how many actually fit?” Start with the <b>Call column</b>.",
      "A good call is a true positive (TP). An unnecessary call is a false positive (FP). Count the good calls, then divide by all calls. Skipped homes stay out of this calculation.",
      "Toggle a call on an over-budget home. See why precision changes even if you still find the same affordable homes.",
      "Precision · focus on calls",
      "Calculate precision",
    ],
    [
      "Recall",
      "Did we find every affordable home?",
      "Now imagine affordable homes are rare and you have time to call. <b>Recall</b> asks, “Of all the homes that actually fit, how many did we find?” Start with the <b>Fits row</b>.",
      "A missed affordable home is a false negative (FN). Divide good calls by all affordable homes, including the ones we skipped. We still count good calls on top. The group we divide by changes.",
      "Call every home. You’ll find all four affordable homes. How many extra calls does that take?",
      "Recall · focus on affordable homes",
      "Calculate recall",
    ],
    [
      "F1",
      "How can we balance both goals?",
      "Calling everyone finds every affordable home. Calling only one sure match can give perfect precision. Either strategy can leave the other score low.",
      "<b>F1</b> combines precision and recall using their harmonic mean. It gives more weight to the lower score. A shortcut with counts is twice the good calls divided by twice the good calls plus false alarms and misses.",
      "Try one good call, then call everyone. Compare F1 with the ordinary average. F1 leaves correct skips out, so check the four counts too.",
      "F1 · two scores together",
      "Calculate F1 from counts",
    ],
    [
      "Cutoff",
      "Same accuracy, different mistakes",
      "Return to the probabilities from Chapter 03. We call when the estimated chance meets or exceeds the cutoff. The probabilities stay fixed as we change our calling rule.",
      "A lower threshold usually means more calls and can recover missed homes. A higher threshold can reduce false alarms. Precision can move either way on a small sample.",
      "Compare 30% with 80%. Both get six decisions right. Which cutoff would you choose if missing a home mattered more than making an extra call?",
      "Replay BudgetCheck · validation",
      "Score a cutoff",
    ],
    [
      "Arena",
      "Which model fits your goal?",
      "Compare Chapter 03’s logistic regression with Chapter 04’s tree, now trained on the same 28 homes. Both see only floor area. Both face the same eight validation homes.",
      "Choose your goal before comparing scores. <b>Precision</b> rewards reliable calls. <b>Recall</b> rewards finding affordable homes. <b>F1</b> balances the two. A tie is a reason to inspect the counts.",
      "Change the cutoff and the goal. Then build Model Arena, lock your choice and check it on ten fresh homes. A tiny sample cannot establish a general winner.",
      "Model Arena · validation round",
      "Compare the scores",
    ],
  ];
  const actual = logistic.cases.map(([, price]) => price <= 20);
  const chances = logistic.cases.map(([size]) => logistic.probability(size));
  const training = logistic.counts.flatMap((n, i) =>
    [0, 1, 2, 3].map((k) => [600 + 200 * i, 0, Number(k < n)]),
  );
  const tree = trees.train(training, 2);
  const treeChances = logistic.cases.map(([size]) => {
    let node = tree;
    while (node.children) node = node.children[Number(size > node.t)];
    return node.rows.filter((row) => row[2]).length / node.rows.length;
  });
  const pct = (n) => (n == null ? "N/A" : +(100 * n).toFixed(1) + "%");
  const names = ["Accuracy", "Precision", "Recall", "F1"];
  const ratio = (a, b) => (b ? a / b : null);
  const labels = {
    TP: "Good call",
    FN: "Miss",
    FP: "False alarm",
    TN: "Correct skip",
  };
  const terms = {
    TP: "True positive",
    FN: "False negative",
    FP: "False positive",
    TN: "True negative",
  };
  function score(calls) {
    const results = calls.map(
      (call, j) => (actual[j] === call ? "T" : "F") + (call ? "P" : "N"),
    );
    const counts = { TP: 0, FN: 0, FP: 0, TN: 0 };
    results.forEach((key) => counts[key]++);
    const { TP: a, FN: b, FP: c, TN: d } = counts;
    return {
      results,
      counts,
      values: [
        (a + d) / 8,
        ratio(a, a + c),
        ratio(a, a + b),
        ratio(2 * a, 2 * a + b + c),
      ],
    };
  }
  function choices(id, options, index) {
    return (
      '<div class="row" id="' +
      id +
      '">' +
      options
        .map(
          (option, j) =>
            `<button aria-pressed="${j === index}" class="${j === index ? "active" : ""}">${option}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  function matrix(counts, focus) {
    const cell = (key) =>
      `<button data-cell="${key}" class="${focus.includes(key) ? "focus" : ""}"><strong>${counts[key]}</strong>${labels[key]}<br>(${key})</button>`;
    return `<div class="matrix"><span>Actual ↓</span><b>Call</b><b>Skip</b><b>Fits</b>${cell("TP")}${cell("FN")}<b>Over budget</b>${cell("FP")}${cell("TN")}</div>`;
  }
  function bars(values) {
    return values
      .map(
        (value, j) =>
          `<div class="metric"><b>${names[j]}</b><div><span style="width:${100 * (value || 0)}%"></span></div><b>${pct(value)}</b></div>`,
      )
      .join("");
  }
  let calls, cutoff;
  function open(n, reset) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    if (reset || n === 1 || !calls) {
      cutoff = 50;
      calls = chances.map((p) => p >= 0.5);
    }
    let selected = "FN",
      goal = 3,
      strategy = 0;
    if (n === 4)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Where does the F1 formula come from?</summary><p>Precision and recall each count good calls on top. Add those two counts, then add the two group sizes underneath. The result is 2 × TP ÷ (all calls + all affordable homes).</p><p>That is the harmonic mean, 2 × precision × recall ÷ (precision + recall), when both scores are positive. With one good call and no other calls, precision is 100% and recall is 25%. The ordinary average is 62.5%, but F1 is 2 ÷ (1 + 4) = 40%.</p></details>",
      );
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day1/05_model_evaluation/README.md">Open Model Arena lab ↗</a>',
      );
    if (n >= 5) {
      if (n === 5) cutoff = 30;
      c.innerHTML =
        slider("cutoff", "Call threshold · %", 5, 95, cutoff, 5) +
        choices("presets", ["30%", "50%", "80%"], [30, 50, 80].indexOf(cutoff));
      c.oninput = () => {
        cutoff = +$("cutoff").value;
        draw();
      };
    }
    function draw() {
      if (n === 0) {
        let correct = 0,
          found = 0;
        v.innerHTML =
          '<div class="homeGrid">' +
          Array.from({ length: 20 }, (_, j) => {
            const call = !!strategy && j < 5,
              fit = j < 2;
            if (call === fit) correct++;
            if (call && fit) found++;
            return `<div class="${fit ? "fits" : ""} ${!!call !== fit ? "wrong" : ""}"><b>${fit ? "Fits" : "Over"}</b>${call ? "Call" : "Skip"}</div>`;
          }).join("") +
          '</div><div class="legend">Over = over budget · Orange border = wrong decision</div>';
        c.innerHTML = choices("strategy", ["Skip all", "Call five"], strategy);
        o.innerHTML = `<b>Accuracy = ${correct}/20 = ${correct * 5}%</b><br>Found ${found} of 2 affordable homes. ${strategy ? "Accuracy dropped, but you found both homes." : "You missed every home you could afford."}`;
        code.textContent = `# Include both kinds of correct decision.
good_calls = ${found}
correct_skips = ${correct - found}
print((good_calls + correct_skips) / 20)`;
        return;
      }
      if (n >= 5) {
        $("cutoff").value = $("cutoffV").value = cutoff;
        c.querySelectorAll("#presets button").forEach((btn, j) => {
          const active = [30, 50, 80][j] === cutoff;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-pressed", active);
        });
        calls = chances.map((p) => p >= cutoff / 100);
      }
      const { results, counts, values } = score(calls);
      const { TP: a, FN: b, FP: f, TN: d } = counts;
      const setup =
        `# One entry per validation home
fits = [${actual.map(Number).join(", ")}]
` +
        (n >= 5
          ? `chances = [${chances.map((p) => p.toFixed(6)).join(", ")}]
calls = [p >= ${cutoff}/100 for p in chances]`
          : `calls = [${calls.map(Number).join(", ")}]`) +
        `
# Compare each real answer with our choice.
tp = fn = fp = tn = 0
for fit, call in zip(fits, calls):
    if fit and call:
        tp += 1
    elif fit:
        fn += 1
    elif call:
        fp += 1
    else:
        tn += 1
`;
      code.textContent =
        setup +
        [
          "",
          "print([tp, fn], [fp, tn])",
          'print(tp / (tp + fp) if tp + fp else "N/A")',
          "print(tp / (tp + fn))",
          "print(2*tp / (2*tp + fp + fn))",
          `print("Accuracy", (tp + tn) / len(fits))
print("Precision", tp / (tp + fp) if tp + fp else "N/A")
print("Recall", tp / (tp + fn))
print("F1", 2*tp / (2*tp + fp + fn))`,
        ][n];
      if (n <= 4) {
        const focus = [
          [],
          [selected],
          ["TP", "FP"],
          ["TP", "FN"],
          ["TP", "FP", "FN"],
        ][n];
        v.innerHTML = matrix(counts, focus);
        if (n !== 1)
          v.querySelectorAll("button").forEach((el) => {
            el.disabled = true;
            el.style.opacity = 1;
          });
        c.innerHTML =
          '<div class="legend">Toggle any home to change Call or Skip</div><div class="cases">' +
          results
            .map(
              (key, j) =>
                `<button data-home="${j}" aria-pressed="${calls[j]}" class="${focus.includes(key) ? "inGroup" : ""}">V${j + 1} · ${actual[j] ? "Fits" : "Over"}<br>${calls[j] ? "Call" : "Skip"}</button>`,
            )
            .join("") +
          "</div>" +
          choices(
            "plan",
            ["Original", "One good call", "Call all", "Skip all"],
            -1,
          );
        const ids = results
          .map((r, j) => (r === selected ? "V" + (j + 1) : ""))
          .filter(Boolean);
        const average = values[1] == null ? null : (values[1] + values[2]) / 2;
        o.innerHTML = [
          null,
          `<b>${terms[selected]} (${selected}) · ${labels[selected]}</b><br>${ids.length ? ids.join(", ") : "No homes in this box."} · ${counts[selected]} of 8. The four boxes always add up to eight.`,
          a + f
            ? `<b>Precision = ${a} ÷ (${a} + ${f}) = ${pct(values[1])}</b><br>${a} of ${a + f} calls were about affordable homes. ${f} calls were false alarms.`
            : "<b>Precision is undefined.</b> You made zero calls, so there is no group of calls to judge.",
          `<b>Recall = ${a} ÷ (${a} + ${b}) = ${pct(values[2])}</b><br>Found ${a} of 4 affordable homes. Missed ${b}. You also made ${f} unnecessary calls.`,
          `Precision ${pct(values[1])} · Recall ${pct(values[2])} · Average ${pct(average)}<br><b>F1 = ${2 * a} ÷ (${2 * a} + ${f} + ${b}) = ${pct(values[3])}</b><br>${a + f ? "Each good call counts twice because it appears in both groups." : "There were affordable homes and none were found. The count formula gives zero."}`,
        ][n];
        return;
      }
      if (n === 5) {
        v.innerHTML =
          bars(values) +
          table(
            ["Good calls", "Misses", "False alarms", "Correct skips"],
            [[a, b, f, d]],
          );
        o.innerHTML = `<b>${a + f} calls · ${a} of 4 affordable homes found</b><br>At ${cutoff}%, you miss ${b} and make ${f} unnecessary calls.`;
        return;
      }
      const other = score(treeChances.map((p) => p >= cutoff / 100));
      v.innerHTML =
        choices("goal", names, goal) +
        table(
          ["Measure", "Logistic", "Tree"],
          names
            .map((name, j) => [name, pct(values[j]), pct(other.values[j])])
            .concat([
              ["False alarms", f, other.counts.FP],
              ["Misses", b, other.counts.FN],
            ]),
        );
      v.querySelectorAll("tbody tr")[goal].className = "highlight";
      const diff = values[goal] - other.values[goal];
      o.innerHTML = `<b>${names[goal]} · ${Math.abs(diff) < 1e-10 ? "Tie" : diff > 0 ? "Logistic regression leads" : "Decision tree leads"}</b><br>Compare one cutoff on the same eight homes. The final ten answers stay sealed in the project until you lock your choice.`;
      code.textContent = `# Validation probabilities from each model
fits = [${actual.map(Number).join(", ")}]
logistic = [${chances.map((p) => p.toFixed(6)).join(", ")}]
tree = [${treeChances.join(", ")}]
for model in [logistic, tree]:
    calls = [p >= ${cutoff}/100 for p in model]
    tp = sum(y and c for y,c in zip(fits,calls))
    # Compare ${names[goal]} on the same cases.
    print(${["sum(y == c for y,c in zip(fits,calls)) / len(fits)", 'tp / sum(calls) if sum(calls) else "N/A"', "tp / sum(fits)", "2*tp / (sum(fits) + sum(calls))"][goal]})`;
    }
    function click(event) {
      const el = event.target.closest("button");
      if (!el || el.disabled) return;
      const id = el.parentElement.id,
        j = [...el.parentElement.children].indexOf(el);
      if (el.dataset.cell) selected = el.dataset.cell;
      else if (el.dataset.home != null) {
        const index = Number(el.dataset.home);
        calls[index] = !calls[index];
        selected = score(calls).results[index];
      } else if (id === "plan")
        calls = chances.map((p, k) => [p >= 0.5, k === 0, true, false][j]);
      else if (id === "goal") goal = j;
      else if (id === "strategy") strategy = j;
      else if (id === "presets") cutoff = [30, 50, 80][j];
      else return;
      draw();
      if (!el.isConnected) {
        const selector = el.dataset.cell
          ? '[data-cell="' + selected + '"]'
          : el.dataset.home != null
            ? '[data-home="' + el.dataset.home + '"]'
            : "#" + id + " button:nth-child(" + (j + 1) + ")";
        document.querySelector(selector)?.focus({ preventScroll: true });
      }
    }
    v.onclick = c.onclick = click;
    draw();
  }
  return { lessons, open };
})();
