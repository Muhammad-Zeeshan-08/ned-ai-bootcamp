const pipelines = (() => {
  const lessons = [
    [
      "Mismatch",
      "Why did the price jump?",
      "Remember the neighbour model from Chapter 9? It copies the price of the closest home. We trained it on sizes scaled from 800–1,400 sq ft to 0–1. Now someone enters <b>1,050 sq ft</b> for a flat in Clifton.",
      "If we forget to scale the new size, the model compares 1,050 with tiny decimals. The largest training size looks closest. A <b>pipeline</b> keeps the preparation steps and the model together so every new home follows the same rules.",
      "Switch between raw size and the training scale. Watch the closest Clifton home change. Only the preparation changed.",
      "One flat · two possible neighbours",
      "Compare both distances",
    ],
    [
      "Fit",
      "What does the pipeline remember?",
      "Here are the five homes we’ll learn from. A blank size needs a replacement. The <b>median</b> is the middle of the sorted sizes. With four known sizes we average the middle two.",
      "<b>Fit</b> means learn the rules from training rows. <b>Transform</b> means use those rules on a row. The model gets size and area. We keep the price separate as the answer.",
      "Fit the replacement rule, then fill the missing size in E. Notice which two homes give us the median.",
      "Training · five known prices",
      "Fit a missing-value rule",
    ],
    [
      "Numbers",
      "What happens to a number?",
      "A <b>transformer</b> takes data in and returns changed data. An imputer fills a blank size with a learned value. The next one scales the result. A Pipeline runs these steps in order.",
      "Our training median is 1,100. The training range spans 600 sq ft. To scale a size, subtract 800 and divide by 600. The number that leaves the first step enters the second.",
      "Try the blank size. Follow the replacement all the way to the scaled value. Then try a size above 1,400.",
      "Numeric branch · fill then scale",
      "Build the numeric pipeline",
    ],
    [
      "Names",
      "What happens to a name?",
      "We can subtract 800 from a size. We can’t subtract it from “Clifton”. Area names need a different sequence. Fill a blank with the most frequent training name, then create a 0 or 1 column for each known area.",
      "Gulshan appears three times and Clifton twice. A blank becomes Gulshan. A new name is different. With <b>handle_unknown='ignore'</b>, the encoder keeps the existing columns and puts zero in both.",
      "Compare Clifton, a blank and New Town. Why does only one of the last two activate a column?",
      "Category branch · fill then encode",
      "Build the category pipeline",
    ],
    [
      "Columns",
      "How do the branches meet?",
      "A <b>ColumnTransformer</b> sends selected columns through different steps. Here it sends sqft to the numeric pipeline and area to the category pipeline. Both branches describe the same home.",
      "It joins their outputs side by side in the order we listed the branches. Two raw fields become three numbers. The price stays outside because the model is learning to predict it.",
      "Send the row through each branch. Join the results, then try another home. Read the column names above the numbers.",
      "ColumnTransformer · one row",
      "Route and join named columns",
    ],
    [
      "Pipeline",
      "How does one call do all that?",
      "The outer <b>Pipeline</b> has two steps. First the ColumnTransformer prepares a numeric row. Then the nearest-neighbour model uses that row to estimate a price.",
      "During <b>fit(X, y)</b>, the first step learns and transforms the training inputs X. The final model learns from those transformed inputs and the prices y. During <b>predict</b>, the fitted steps transform a new row without learning again.",
      "Step through training, then send in our 1,050 sq ft flat. Try another prediction without repeating training. Watch the fitted rules stay fixed.",
      "Train once · predict again",
      "Fit and predict from raw rows",
    ],
    [
      "Studio",
      "What changes inside each fold?",
      "Remember rotating validation groups? If we learn our scale from every home before cross-validation, the held-out homes influence their own evaluation. That’s <b>data leakage</b>.",
      "Pass the whole pipeline to cross-validation. Each round learns fresh replacement values, scales and category columns from that round’s training rows. After evaluation we can fit on all the development rows for new predictions.",
      "Hold out different homes and compare the training ranges. Then build Pipeline Studio to inspect a larger batch and its predictions.",
      "Pipeline Studio · check the fit",
      "Fit only on training rows",
    ],
  ];
  const raw = [
    [800, "Gulshan", 14],
    [1000, "Clifton", 25],
    [1200, "Gulshan", 20],
    [1400, "Clifton", 33],
    [null, "Gulshan", 18],
  ];
  const test = [
    [1050, "Clifton"],
    [null, "Gulshan"],
    [950, null],
    [1250, "New Town"],
  ];
  const fmt = (x) => Number(x.toFixed(3));
  const scaled = (x) => (x - 800) / 600;
  const encode = (name) =>
    ["Clifton", "Gulshan"].map((a) => Number(a === (name ?? "Gulshan")));
  const vector = ([x, a]) => [scaled(x ?? 1100), ...encode(a)];
  const describe = ([x, a]) =>
    (x ?? "Blank") + " sq ft · " + (a ?? "Blank area");
  const choices = (id, items, selected) =>
    '<div class="row" id="' +
    id +
    '">' +
    items
      .map(
        (t, j) =>
          `<button aria-pressed="${j === selected}" class="${j === selected ? "active" : ""}">${t}</button>`,
      )
      .join("") +
    "</div>";
  const box = (label, value, active = true) =>
    `<div class="pipeBox ${active ? "lit" : ""}"><span>${label}</span><b>${active ? value : "Waiting"}</b></div>`;
  const down = '<div class="pipeArrow" aria-hidden="true">↓</div>';
  const base = `import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

X = pd.DataFrame({
    "sqft": [800, 1000, 1200, 1400, np.nan],
    "area": ["Gulshan", "Clifton", "Gulshan",
             "Clifton", "Gulshan"]
})
y = [14, 25, 20, 33, 18]  # million PKR
`;
  const num = `
# Fill first, then scale.
numbers = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", MinMaxScaler())
])
`;
  const cat = `
# Keep the same columns for future names.
names = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore",
                             sparse_output=False))
])
`;
  const join = `
from sklearn.compose import ColumnTransformer
prepare = ColumnTransformer([
    ("numbers", numbers, ["sqft"]),
    ("names", names, ["area"])
])
`;
  const full = `
from sklearn.neighbors import KNeighborsRegressor
model = Pipeline([
    ("prepare", prepare),
    ("price", KNeighborsRegressor(n_neighbors=1))
])
`;
  function open(n) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    let step = 0,
      pick = 0;
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day2/10_pipelines/README.md">Open Pipeline Studio lab ↗</a>',
      );
    if (n === 2)
      c.innerHTML =
        slider("sqft", "Size · sq ft", 800, 1600, 1050, 50) +
        '<button id="blank">Use a blank size</button>';
    function draw() {
      if (n === 0) {
        const x = pick ? scaled(1050) : 1050;
        const options = raw.filter((r) => r[1] === "Clifton");
        const gaps = options.map(([s]) => Math.abs(x - scaled(s)));
        const winner = gaps[0] < gaps[1] ? 0 : 1;
        v.innerHTML =
          box("Value sent for size", fmt(x)) +
          down +
          table(
            ["Size", "Scaled", "Gap", "PKR M"],
            options.map(([s, , price], j) => [
              s,
              fmt(scaled(s)),
              fmt(gaps[j]),
              price,
            ]),
          );
        v.querySelectorAll("tbody tr")[winner].className = "highlight";
        c.innerHTML = choices(
          "option",
          ["Forget scaling", "Use training scale"],
          pick,
        );
        o.innerHTML = `<b>Estimate · PKR ${options[winner][2]} million</b><br>${pick ? "(1,050 − 800) ÷ 600 ≈ 0.417. The closest home is 1,000 sq ft." : "Both gaps mix raw square feet with scaled values. A model can produce an answer even when the inputs are wrong."}`;
        code.textContent = `# Both neighbours are in Clifton.
incoming = ${pick ? "(1050 - 800) / 600" : "1050  # deliberately unscaled"}
for size in [1000, 1400]:
    gap = abs(incoming - (size - 800) / 600)
    print(size, gap)`;
      }
      if (n === 1) {
        v.innerHTML = table(
          ["Home", "Sq ft", "Area", "PKR M"],
          raw.map(([s, a, y], j) => [
            "ABCDE"[j],
            s ?? (step === 2 ? 1100 : "Blank"),
            a,
            y,
          ]),
        );
        const rows = v.querySelectorAll("tbody tr");
        if (step === 1) {
          rows[1].className = "highlight";
          rows[2].className = "highlight";
        }
        if (step === 2) rows[4].className = "highlight";
        c.innerHTML =
          '<button class="primary" id="advance">' +
          ["Fit on sizes", "Transform the size column", "Start again"][step] +
          "</button>";
        o.innerHTML = [
          "Which sizes sit in the middle of 800, 1,000, 1,200 and 1,400?",
          "<b>Fit</b> · (1,000 + 1,200) ÷ 2 = 1,100. The rule is ready. Home E is still blank.",
          "<b>Transform</b> · E now has 1,100 sq ft. This is a replacement, so the true size remains unknown.",
        ][step];
        code.textContent =
          base +
          `
fill = SimpleImputer(strategy="median")
fill.fit(X[["sqft"]])
print(fill.statistics_)  # learned value
print(fill.transform(X[["sqft"]]))`;
      }
      if (n === 2 || n === 3) {
        const numeric = n === 2;
        const names = ["Clifton", "Gulshan", null, "New Town"];
        const x = numeric ? (pick ? null : +$("sqft").value) : names[pick];
        const filled = x ?? (numeric ? 1100 : "Gulshan");
        const result = numeric
          ? fmt(scaled(filled))
          : "[" + encode(x).join(", ") + "]";
        v.innerHTML =
          box("Raw " + (numeric ? "size" : "area"), x ?? "Blank") +
          down +
          box(numeric ? "Fill · median" : "Fill · most frequent", filled) +
          down +
          box(
            numeric ? "Scale · Min-Max" : "Encode · Clifton, Gulshan",
            result,
          );
        if (numeric) {
          $("sqftV").value = x ?? "Blank";
          $("sqft").disabled = !!pick;
          $("blank").textContent = pick
            ? "Restore size slider"
            : "Use a blank size";
          o.innerHTML = `<b>(${filled} − 800) ÷ 600 ≈ ${result}</b><br>${filled > 1400 ? "Above 1 because this home exceeds the training maximum." : "Training minimum 800 · training maximum 1,400. The new row cannot change them."}`;
        } else {
          c.innerHTML = choices(
            "option",
            ["Clifton", "Gulshan", "Blank", "New Town"],
            pick,
          );
          o.innerHTML = [
            "Clifton activates the first column.",
            "Gulshan activates the second column.",
            "The blank is filled before encoding. It becomes Gulshan.",
            "The name is present but unfamiliar. Both bits are zero. Flag it for review.",
          ][pick];
        }
        const name = numeric ? "numbers" : "names",
          column = numeric ? "sqft" : "area";
        code.textContent =
          base +
          (numeric ? num : cat) +
          `
${name}.fit(X[["${column}"]])
new = pd.DataFrame({"${column}": [${x === null ? "np.nan" : JSON.stringify(x)}]})
print(${name}.transform(new))`;
      }
      if (n === 4 || n === 5) {
        const row = test[pick],
          vec = vector(row),
          values = vec.map(fmt);
        const pyRow = `new = pd.DataFrame({"sqft": [${row[0] ?? "np.nan"}],
                    "area": [${row[1] ? JSON.stringify(row[1]) : "np.nan"}]})
`;
        const choose = choices(
          "example",
          ["Clifton", "Blank size", "Blank area", "New Town"],
          pick,
        );
        if (n === 4) {
          v.innerHTML =
            box("Raw row", describe(row)) +
            down +
            '<div class="pipeSplit">' +
            box("sqft · fill → scale", values[0], step >= 1) +
            box(
              "area · fill → encode",
              "[" + vec.slice(1).join(", ") + "]",
              step >= 1,
            ) +
            "</div>" +
            down +
            box(
              "Join · size, Clifton, Gulshan",
              "[" + values.join(", ") + "]",
              step === 2,
            );
          c.innerHTML =
            choose +
            '<button class="primary" id="advance">' +
            ["Run both branches", "Join the columns", "Replay"][step] +
            "</button>";
          o.innerHTML = [
            "Choose a listing. Which column should be scaled?",
            "Two parallel branches. Both outputs still belong to one home.",
            "<b>One row, three columns.</b> The order stays fixed even for a missing or unfamiliar area.",
          ][step];
          code.textContent =
            base +
            num +
            cat +
            join +
            pyRow +
            `prepare.fit(X)
print(prepare.get_feature_names_out())
print(prepare.transform(new))`;
        } else {
          const candidates = raw
            .map((r) => ({
              r,
              d: Math.hypot(...vector(r).map((x, j) => x - vec[j])),
            }))
            .sort((a, b) => a.d - b.d);
          const best = candidates[0].r;
          v.innerHTML =
            box(
              "1 · Fit preparation on X",
              "Median 1,100 · scale 800–1,400 · two areas",
              step >= 1,
            ) +
            down +
            box(
              "2 · Fit the price model",
              "5 prepared rows + 5 prices",
              step >= 2,
            ) +
            down +
            box(
              "3 · Transform the new home",
              "[" + values.join(", ") + "]",
              step >= 3,
            ) +
            down +
            box(
              "4 · Predict from the nearest home",
              "PKR " + best[2] + " million",
              step === 4,
            );
          c.innerHTML =
            (step >= 2 ? choose : "") +
            '<button class="primary" id="advance">' +
            [
              "Fit preparation",
              "Fit the model",
              "Transform this home",
              "Predict the price",
              "Predict another home",
            ][step] +
            "</button>";
          o.innerHTML = [
            "First call fit(X, y). We’ll pause between its two steps.",
            "The rules were learned from the five training homes. Transform those homes before fitting the model.",
            "<b>Training complete.</b> Choose a listing. One predict call runs the next two steps.",
            "<b>" +
              describe(row) +
              "</b> now uses the same columns as the training homes.",
            `Closest training home · ${"ABCDE"[raw.indexOf(best)]}. The model copies its recorded price. ${pick === 3 ? "New Town was unseen. Treat this estimate cautiously." : "Training rules stayed fixed."}`,
          ][step];
          code.textContent =
            base +
            num +
            cat +
            join +
            full +
            `
# Fit once on raw rows and known prices.
model.fit(X, y)
` +
            pyRow +
            "print(model.predict(new))";
        }
      }
      if (n === 6) {
        const train = raw.filter((_, j) => j !== pick),
          sizes = train.map((r) => r[0]).filter((x) => x != null);
        const lo = Math.min(...sizes),
          hi = Math.max(...sizes),
          median =
            (sizes[Math.floor((sizes.length - 1) / 2)] +
              sizes[Math.floor(sizes.length / 2)]) /
            2;
        const value = raw[pick][0] ?? median;
        v.innerHTML = table(
          ["Home", "Size", "Role"],
          raw.map(([s], j) => [
            "ABCDE"[j],
            s ?? "Blank",
            j === pick ? "Validation" : "Training",
          ]),
        );
        v.querySelectorAll("tbody tr")[pick].className = "highlight";
        c.innerHTML = choices(
          "option",
          [..."ABCDE"].map((t) => "Hold " + t),
          pick,
        );
        o.innerHTML = `<b>Training median ${median} · range ${lo}–${hi}</b><br>Validation size · (${value} − ${lo}) ÷ ${hi - lo} ≈ ${fmt((value - lo) / (hi - lo))}. ${value < lo || value > hi ? "Outside 0–1 is fine. The held-out home did not set the scale." : "No validation value was used to learn these rules."}`;
        code.textContent =
          base +
          num +
          cat +
          join +
          full +
          `
# Hold out home ${"ABCDE"[pick]}.
model.fit(X.drop(${pick}), y[:${pick}] + y[${pick + 1}:])
print(model["prepare"].transform(X.iloc[[${pick}]]))`;
      }
    }
    c.oninput = draw;
    c.onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn || btn.id === "sqft") return;
      const id = btn.id || btn.parentElement.id,
        j = [...btn.parentElement.children].indexOf(btn);
      if (id === "advance")
        step = n === 5 && step === 4 ? 2 : (step + 1) % (n === 5 ? 5 : 3);
      else if (id === "blank") pick = 1 - pick;
      else {
        pick = j;
        if (n === 5) step = 2;
      }
      draw();
      if (!btn.isConnected)
        (btn.id ? $(id) : $(id)?.children[j])?.focus({ preventScroll: true });
    };
    draw();
  }
  return { lessons, open, raw, vector };
})();
