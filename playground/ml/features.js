const features = (() => {
  const lessons = [
    [
      "Raw data",
      "What can the model see?",
      "A buyer asks what a Karachi flat might cost. The listing gives its size, neighbourhood and construction year. A <b>feature</b> is a clue we give the model. The price is the <b>target</b> we want it to estimate.",
      "<b>Feature engineering</b> means choosing or creating clues that help a model spot a useful pattern. Before doing arithmetic, ask what each column means and whether we would know it on a new listing.",
      "Pick a column. Can the model use it as it is? Find the answer we must keep hidden and the missing clue we could fill.",
      "One listing · five columns",
      "Separate clues and target",
    ],
    [
      "Create",
      "How old was it when listed?",
      "HomeVote used building age. Suppose our file only contains the construction and listing years. A buyer cares how old the building was <b>at the time of the listing</b>.",
      "Subtract the construction year from the listing year. This gives the model one useful comparison directly. Two homes built in different years can have the same age when listed.",
      "Match home A’s age by changing the year B was built. Try changing the listing year too. Why would using today’s year give the wrong answer?",
      "Create age at listing",
      "Calculate both ages",
    ],
    [
      "Encode",
      "How do we turn a name into numbers?",
      "Giving neighbourhoods codes 1, 2 and 3 invents an order. A distance calculation would treat 1 and 2 as closer than 1 and 3. The names alone tell us nothing about that.",
      "<b>One-hot encoding</b> creates one Yes or No column per neighbourhood. A 1 marks the matching name. The other entries are 0. Now switching from one known neighbourhood to another changes two entries every time.",
      "Choose each neighbourhood to build its vector. Try a name absent from training. Our encoder ignores unknown names, so no known column lights up.",
      "One name becomes a vector",
      "Encode a neighbourhood",
    ],
    [
      "Distance",
      "Why can the units change a match?",
      "Remember finding similar homes with vectors? A neighbour model compares distances. Imagine matching a 30-year-old customer earning PKR 60,000 a month to two other customers.",
      "We square the age gap and income gap, add them and take the square root. In rupees, even a modest income difference can overwhelm years of age. <b>Scaling</b> changes the numbers each clue contributes.",
      "Switch from rupees to thousands of rupees. The people stay the same. Which neighbour wins? Then try scaling both gaps by their training ranges.",
      "Find the nearest neighbour",
      "Measure both distances",
    ],
    [
      "Min-Max",
      "Where are we between the ends?",
      "Return to building ages. Our four training homes are 10, 10, 30 and 30 years old. We want the youngest at 0 and the oldest at 1.",
      "<b>Min-Max scaling</b>, often called normalization, subtracts the smallest value to start at zero. Divide by the range (largest minus smallest) to express the distance as a fraction of the full span.",
      "Try 10, 20 and 30 years. Then try 40. A new example can land outside the training range. We keep the same ruler.",
      "Min-Max · ages in years",
      "Place an age on the range",
    ],
    [
      "Standardize",
      "How far from average?",
      "<b>Standardization</b> uses the training average as zero. One unit is a typical amount of spread called the <b>standard deviation</b>. A negative value means below average.",
      "The mean of 10, 10, 30 and 30 is 20. Each age is 10 years from it, so here the standard deviation is 10 years. Subtract the mean, then divide by that spread. The result is a <b>z-score</b>.",
      "Try 20 years, then 10 and 30. Open the calculation to see why we square the gaps and take the square root.",
      "Standardization · same four homes",
      "Calculate a z-score",
    ],
    [
      "Compare",
      "Two rulers, one home",
      "Min-Max asks <b>where between the extremes?</b> Standardization asks <b>how many standard deviations from the mean?</b> Both preserve the order of the ages.",
      "Use Min-Max for a chosen training range. For a varying column, standardization gives the training values a mean of 0 and standard deviation of 1. Neither removes unusual values (outliers). A very old building can change both rulers.",
      "Set the new home to 25 years. Compare both scores. Now change one training age from 30 to 90. Which parts of the calculations moved?",
      "Compare scales side by side",
      "Compute both scores",
    ],
    [
      "Leakage",
      "Who gets to set the ruler?",
      "Suppose we set aside a 60-year-old home for validation. If we include it when learning the scale, our training values depend on a home we were supposed to keep unseen. That’s <b>data leakage</b>.",
      "Split first. <b>Fit</b> learns the minimum, maximum or average from training rows. <b>Transform</b> applies those same numbers to other rows. Missing-value replacements and category lists follow the same rule.",
      "Switch between the two ways of fitting. Change the held-out age. In a fair comparison, the training scores should stay put.",
      "Keep validation separate",
      "Check which ages set the scale",
    ],
    experiments.select,
    [
      "FeatureLab",
      "Did the change actually help?",
      "A three-neighbour price estimator finds the three closest training homes and averages their prices. This is <b>k-nearest neighbours</b>, or KNN, with k = 3. Here we compare size and age.",
      "Scaling changes how these clues count towards distance. It can change the neighbours and the estimate. Trees usually need less scaling because each question compares just one column at a time.",
      "Choose a scale, then reveal the actual price. Try changing the age of the listing. In FeatureLab, judge each recipe on multiple validation homes.",
      "FeatureLab · pick three neighbours",
      "Average the chosen neighbours",
    ],
  ];
  const places = ["Clifton", "Gulshan", "PECHS"];
  const avg = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const stats = (xs) => {
    const min = Math.min(...xs),
      max = Math.max(...xs),
      mean = avg(xs);
    const sd = Math.sqrt(avg(xs.map((x) => (x - mean) ** 2)));
    return {
      min,
      max,
      mean,
      sd,
      range: (x) => (x - min) / (max - min),
      z: (x) => (x - mean) / sd,
    };
  };
  const display = (n) => Number(n.toFixed(3));
  function scaleLine(name, low, high, position, value) {
    const left = 10 + 80 * position;
    const marks =
      low === "−0.5"
        ? ["−0.5", "0", "0.5", "1", "1.5"]
        : low === "−2"
          ? ["−2", "−1", "0", "1", "2"]
          : high === 40
            ? [0, 10, 20, 30, 40]
            : [low, high];
    return `<div class="ruler"><b>${name}</b><strong>${display(value)}</strong><div class="rail"><span style="left:${left}%"></span></div><div class="ticks">${marks.map((text, j) => `<span style="left:${10 + (80 * j) / (marks.length - 1)}%">${text}</span>`).join("")}</div></div>`;
  }
  function buttons(items, selected) {
    return (
      '<div class="row" id="featureOptions">' +
      items
        .map(
          (t, j) =>
            `<button aria-pressed="${j === selected}" class="${j === selected ? "active" : ""}">${t}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  let age = 25;
  function open(n, reset) {
    if (n === 8) return experiments.columns();
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    let selected = 0,
      revealed = false;
    if (reset || n === 4) age = 25;
    if (n === 1)
      c.innerHTML =
        slider("listed", "Year listed", 2020, 2026, 2025) +
        slider("built", "Year built", 1980, 2020, 2015);
    if (n >= 4 && n <= 6)
      c.innerHTML =
        slider("newAge", "Age of new home · years", 0, 40, age) +
        (n === 6 ? slider("oldest", "Oldest training age", 30, 90, 30, 5) : "");
    if (n === 5)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>How do we get 10 years of spread?</summary><p>Subtract 20 from each age. The gaps are −10, −10, +10 and +10. Adding would cancel them. Squaring gives 100, 100, 100 and 100.</p><p>Average the squares. Their mean is 100 years squared. Its square root, √100 = 10, returns us to years. We divide by all four rows here, just like StandardScaler.</p></details>",
      );
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Does normalization always mean Min-Max?</summary><p>In this lesson we scale each column across homes. In the Vector Playground, making a unit vector scaled one row to length 1. Scikit-learn calls that row operation Normalizer. For this lesson use MinMaxScaler or StandardScaler.</p><p>A constant training column has no spread. Avoid dividing by zero. Both scikit-learn scalers map its training values to zero with their default settings.</p></details>",
      );
    if (n === 7)
      c.innerHTML =
        buttons(["Training only", "Include validation"], 0) +
        slider("held", "Validation home · years", 30, 90, 60);
    if (n === 9) {
      c.innerHTML =
        buttons(["Original units", "Min-Max", "Standardize"], 0) +
        slider("queryAge", "Age of 1,100 sq ft home", 5, 35, 10, 5) +
        '<button class="primary" id="answer">Reveal recorded price</button>';
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day2/07_feature_engineering/README.md">Open FeatureLab lab ↗</a>',
      );
    }
    function draw() {
      c.querySelectorAll("input").forEach(
        (el) => ($(el.id + "V").value = el.value),
      );
      if (n === 0) {
        const columns = ["Size", "Area", "Built", "Bedrooms", "Price"];
        v.innerHTML = table(
          ["Field", "Example value"],
          columns.map((key, j) => [
            key,
            ["1,200 sq ft", "Clifton", "2005", "Missing", "PKR 24 million"][j],
          ]),
        );
        v.querySelectorAll("tbody tr")[selected].className = "highlight";
        c.innerHTML = buttons(columns, selected);
        o.innerHTML = [
          "<b>Numeric clue.</b> We can measure size before the seller sets a price.",
          "<b>Category.</b> Encode the name as numbers without inventing a rank.",
          "<b>Raw year.</b> Combine it with the listing year to get age.",
          "<b>Missing clue.</b> For training counts 1, 2, 2, 3, 7, the middle value (median) is 2. Use 2 as a replacement, knowing it is a guess.",
          "<b>Target.</b> We need known prices to check predictions. Keep price and anything computed from it out of the inputs.",
        ][selected];
        code.textContent = `from statistics import median
# Use known training counts for the missing value.
rooms = median([1, 2, 2, 3, 7])
clues = [1200, "Clifton", 2005, rooms]
target = 24  # million PKR
print(clues, target)`;
      }
      if (n === 1) {
        const y = +$("listed").value,
          b = +$("built").value;
        v.innerHTML =
          table(
            ["Home", "Built", "Listed", "Age"],
            [
              ["A", 2002, 2022, 20],
              ["B", b, y, y - b],
            ],
          ) +
          scaleLine(
            "Home B · years since construction",
            "0",
            "46",
            (y - b) / 46,
            y - b,
          );
        o.innerHTML = `<b>${y} − ${b} = ${y - b} years.</b> ${y - b === 20 ? "Same age at listing!" : "Try a construction year of " + (y - 20) + "."} Using today’s date would make old listings appear older each year.`;
        code.textContent = `# Use the year known at listing time.
print(2022 - 2002)
print(${y} - ${b})`;
      }
      if (n === 2) {
        const options = places.concat("New area");
        const vector = places.map((_, j) => Number(j === selected));
        v.innerHTML =
          '<div class="featureVector">' +
          places
            .map(
              (p, j) =>
                `<div class="${vector[j] ? "highlight" : ""}">${p}<strong>${vector[j]}</strong></div>`,
            )
            .join("") +
          "</div>";
        c.innerHTML = buttons(options, selected);
        o.innerHTML = `<b>${options[selected]} → [${vector.join(", ")}]</b><br>${selected === 3 ? "No match. The model has no specific training evidence for this name." : "Keep this column order for every home."}`;
        code.textContent = `known = ["Clifton", "Gulshan", "PECHS"]
area = "${options[selected]}"
# int converts True to 1 and False to 0.
print([int(area == name) for name in known])`;
      }
      if (n === 3) {
        const divAge = [1, 1, 30][selected],
          divPay = [1, 1000, 60000][selected];
        const gaps = [
          [1 / divAge, 5000 / divPay],
          [14 / divAge, 1000 / divPay],
        ];
        const distances = gaps.map(([a, p]) => Math.hypot(a, p));
        v.innerHTML =
          table(
            ["Customer", "Age", "Income · PKR"],
            [
              ["You", 30, "60,000"],
              ["A", 31, "65,000"],
              ["B", 44, "61,000"],
            ],
          ) +
          distances
            .map(
              (d, j) =>
                `<div class="metric"><b>Gap ${"AB"[j]}</b><div><span style="width:${(100 * d) / Math.max(...distances)}%"></span></div><b>${display(d)}</b></div>`,
            )
            .join("");
        c.innerHTML = buttons(["Rupees", "Thousands", "Scale both"], selected);
        o.innerHTML =
          `<b>${distances[0] < distances[1] ? "A" : "B"} is closer.</b> ${["Income dominates in rupees.", "The same income gaps are now 5 and 1.", "Imagine training ages of 20–50 and incomes of PKR 30,000–90,000. Divide the gaps by 30 years and 60,000 rupees respectively."][selected]}<br>` +
          gaps
            .map(
              ([a, p], j) =>
                `${"AB"[j]} · √(${display(a)}² + ${display(p)}²) ≈ ${display(distances[j])}`,
            )
            .join("<br>");
        code.textContent = `from math import hypot
# hypot(a, b) computes the straight-line distance.
for years, rupees in [(1, 5000), (14, 1000)]:
    print(hypot(years / ${divAge}, rupees / ${divPay}))`;
      }
      if (n >= 4 && n <= 6) {
        age = +$("newAge").value;
        const xs = [10, 10, 30, n === 6 ? +$("oldest").value : 30],
          s = stats(xs);
        const max = Math.max(40, s.max);
        v.innerHTML =
          '<div class="legend">Training ages · ' +
          xs.join("　") +
          "</div>" +
          scaleLine("New age · years", "0", max, age / max, age);
        const range = `(${age} − 10) ÷ (${s.max} − 10) ≈ <b>${display(s.range(age))}</b>`;
        const z = `(${age} − ${s.mean}) ÷ ${display(s.sd)} ≈ <b>${display(s.z(age))}</b>`;
        if (n === 4) {
          v.innerHTML += scaleLine(
            "Min-Max score",
            "−0.5",
            "1.5",
            age / 40,
            s.range(age),
          );
          o.innerHTML =
            range +
            "<br>" +
            (age < 10 || age > 30
              ? "Outside 0 to 1 because the new age is outside the training range."
              : "The training range spans 20 years. Halfway is 0.5.");
        } else if (n === 5) {
          v.innerHTML += scaleLine(
            "Standardized score",
            "−2",
            "+2",
            age / 40,
            s.z(age),
          );
          o.innerHTML =
            z +
            "<br>" +
            (age === 20
              ? "Right at the training mean."
              : Math.abs(s.z(age)) +
                " standard deviations " +
                (age < 20 ? "below" : "above") +
                " the training mean.");
        } else {
          v.innerHTML += table(
            ["Method", "Zero at", "One unit", "Score"],
            [
              ["Min-Max", 10, s.max - 10, display(s.range(age))],
              ["Standard", s.mean, display(s.sd), display(s.z(age))],
            ],
          );
          o.innerHTML = "Min-Max · " + range + "<br>Standard · " + z;
        }
        code.textContent =
          `from statistics import mean, pstdev
ages = [${xs.join(", ")}]
new = ${age}
` +
          (n !== 5
            ? `# Training minimum and range
print((new - min(ages)) / (max(ages) - min(ages)))
`
            : "") +
          (n !== 4
            ? `# Spread uses all four training rows.
print((new - mean(ages)) / pstdev(ages))`
            : "");
      }
      if (n === 7) {
        const held = +$("held").value,
          max = selected ? held : 30;
        const scale = (x) => display((x - 10) / (max - 10));
        v.innerHTML = table(
          ["Group", "Age", "Min-Max"],
          [10, 10, 30, 30, held].map((x, j) => [
            j === 4 ? "Validation" : "Training",
            x,
            scale(x),
          ]),
        );
        v.querySelector("tbody tr:last-child").className = "highlight";
        o.innerHTML = `<b>${selected ? "Leakage" : "Training only"}</b> · Fitted range 10 to ${max}. ${selected ? "The validation home helped set the scale. Watch the 30-year-old training homes as you move the slider." : "Training age 30 stays at 1, even if validation is older."}`;
        code.textContent = `train = [10, 10, 30, 30]
held = ${held}
# ${selected ? "Deliberate leakage for comparison" : "Fit on training values only"}
fit_rows = train${selected ? " + [held]" : ""}
lo, hi = min(fit_rows), max(fit_rows)
print([(x-lo)/(hi-lo) for x in train + [held]])`;
      }
      if (n === 9) {
        const homes = [
          [1080, 35, 14],
          [1120, 30, 16],
          [1040, 25, 17],
          [1000, 10, 22],
          [1200, 10, 26],
          [1400, 5, 30],
        ];
        const size = stats(homes.map((h) => h[0])),
          years = stats(homes.map((h) => h[1]));
        const dx = [1, size.max - size.min, size.sd][selected],
          dy = [1, years.max - years.min, years.sd][selected];
        const q = +$("queryAge").value;
        const rows = homes
          .map(([s, y, p]) => [
            s,
            y,
            p,
            Math.hypot((s - 1100) / dx, (y - q) / dy),
          ])
          .sort((a, b) => a[3] - b[3]);
        const prices = rows.slice(0, 3).map((r) => r[2]),
          guess = avg(prices);
        v.innerHTML =
          '<div class="legend">Closest three highlighted · prices in million PKR</div>' +
          table(
            ["Sq ft", "Age", "Price", "Distance"],
            rows.map(([s, y, p, d]) => [s, y, p, display(d)]),
          );
        v.querySelectorAll("tbody tr:nth-child(-n+3)").forEach(
          (tr) => (tr.className = "highlight"),
        );
        $("answer").disabled = q !== 10;
        $("answer").textContent =
          q !== 10
            ? "Recorded example is 10 years old"
            : revealed
              ? "Hide price"
              : "Reveal recorded price";
        o.innerHTML =
          `(${prices.join(" + ")}) ÷ 3 ≈ <b>${display(guess)} million</b>.` +
          (revealed && q === 10
            ? ` Actual price 24 million. Absolute error ≈ ${display(Math.abs(guess - 24))} million.`
            : "");
        code.textContent = `from statistics import mean
# Prices of the three closest training homes
prices = [${prices.join(", ")}]
print(mean(prices))`;
      }
    }
    c.onclick = (e) => {
      const el = e.target.closest("button");
      if (!el) return;
      if (el.id === "answer") revealed = !revealed;
      else {
        selected = [...el.parentElement.children].indexOf(el);
        el.parentElement.querySelectorAll("button").forEach((b, j) => {
          b.classList.toggle("active", j === selected);
          b.setAttribute("aria-pressed", j === selected);
        });
      }
      draw();
      if (!el.isConnected)
        c.querySelectorAll("button")[selected].focus({ preventScroll: true });
    };
    c.oninput = draw;
    draw();
  }
  return { lessons, open };
})();
