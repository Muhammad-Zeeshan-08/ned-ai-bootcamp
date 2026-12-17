const inference = (() => {
  const lessons = [
    [
      "Fit or predict",
      "Do we train for every visitor?",
      "Imagine opening a property app. You want a price for a 1,050 sq ft Clifton flat. Would you expect the app to study every past sale again while you wait?",
      "<b>Training</b> uses homes with known prices. Here, <b>fit</b> learns preparation rules and stores examples for comparison. <b>Inference</b> uses that fitted pipeline to estimate a missing answer with <b>predict</b>.",
      "Switch to inference. Which column disappears from the input? Where does the estimated price come from?",
      "Five sales · one new listing",
      "Train once and predict",
    ],
    [
      "What to keep",
      "Is saving the last step enough?",
      "Chapter 10 turned size and area into three numbers. Our neighbour model only knows those numbers. It has no idea what the word Clifton means.",
      "The <b>fitted pipeline</b> remembers the replacement size of 1,100, the 800–1,400 scale, the area column order and the model. Keeping them together lets the next visitor send ordinary listing details.",
      "Try the model alone. Then restore the whole pipeline. Follow the same two inputs through both routes.",
      "Same listing · different files",
      "Inspect the saved steps",
    ],
    [
      "Joblib",
      "What survives a restart?",
      "Python keeps the fitted pipeline in working memory. Closing Python clears that memory. <b>Joblib</b> can write the fitted object to a file with <b>dump</b> and restore it later with <b>load</b>.",
      "The file stays on disk until you remove it. Load only files you created or trust because loading can execute code. Use the same Python and package versions that created the file.",
      "Save, close Python, load in a fresh session and predict. Watch the two boxes separately. Run scripts 01 and 02 to repeat this for real.",
      "Offline simulation · memory and disk",
      "Save and reload with Joblib",
    ],
    [
      "Reuse",
      "Can one file serve many homes?",
      "A visitor changes the size or selects another neighbourhood. The app sends the new values through the same fitted pipeline. Only the input changes.",
      "For each request, the pipeline scales the size and creates the Clifton and Gulshan flags. The model finds the nearest example and copies its price. The visitor’s estimate never becomes a new training answer.",
      "Send two different homes, then send the first again. Compare the estimates and count the loads.",
      "Practice pipeline · one running session",
      "Reuse the loaded object",
    ],
    [
      "API",
      "How does Streamlit ask FastAPI?",
      "An <b>API</b> is an agreed way for programs to talk. FastAPI lets us give a Python function an address. A visitor fills in the Streamlit form. Streamlit sends the listing to <b>POST /predict</b>. JSON is the text format used to name each value.",
      "For PricePoint we now use 36 fictional listings, add bedrooms and average three neighbours. The server loads this larger pipeline once at startup. A response includes the estimate in millions of PKR and the model version.",
      "Pick a listing and send the request. Compare the JSON going in with what comes back. The numbers here are recorded examples from the lab.",
      "Offline replay · three 2-bedroom listings",
      "Send JSON to a running server",
    ],
    [
      "Validation",
      "What if a visitor sends a typo?",
      "A size of −50 makes no sense. Even a sensible number like 2,500 is outside our demo’s range. <b>Input validation</b> checks whether a request follows the app’s rules before it reaches the model.",
      "We require whole numbers for size (800–1,600) and bedrooms (2–4), plus one supported area. FastAPI uses a Pydantic schema, a list of fields and rules. HTTP <b>422</b> means this input needs fixing. <b>200</b> means success.",
      "Try a quoted number. Our strict rule rejects text even if it looks numeric. Try a missing field, then restore the valid request.",
      "Offline simulation · request checks",
      "Test the input rules locally",
    ],
    [
      "PricePoint",
      "Build your first prediction API",
      "A saved pipeline answers one question. A server lets many visitors ask it. Your job is to connect the file, the input checks and the prediction function.",
      "The server starts before the first visitor arrives. Each request must pass validation. The response tells the caller which model produced the estimate. A successful response still needs evaluation against real outcomes.",
      "Arrange the steps by choosing what happens next. Then open the lab to build and test PricePoint on your machine.",
      "Build order · from training to response",
      "Test the finished API",
    ],
  ];
  const box = (k, x, lit = true) =>
    `<div class="pipeBox ${lit ? "lit" : ""}"><span>${k}</span><b>${x}</b></div>`;
  const flow = (...items) => items.join('<div class="pipeArrow">↓</div>');
  const sample = (x) =>
    '<pre class="requestSample">' + JSON.stringify(x, null, 2) + "</pre>";
  const base = `from housing import train
import pandas as pd

# Fit on five homes with known prices.
pipeline = train(practice=True)
home = pd.DataFrame([{"sqft": 1050, "area": "Clifton"}])
`;
  function open(n) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    const { raw, vector } = pipelines;
    const price = (row) => {
      const point = vector(row);
      const distance = (r) =>
        Math.hypot(...vector(r).map((x, i) => x - point[i]));
      return [...raw].sort((a, b) => distance(a) - distance(b))[0][2];
    };
    const display = (r) =>
      "[" +
      vector(r)
        .map((x) => Number(x.toFixed(3)))
        .join(", ") +
      "]";
    const flat = [1050, "Clifton"];
    const valid = { sqft: 1050, bedrooms: 2, area: "Clifton" };
    function choices(names, run, initial = 0) {
      c.innerHTML =
        '<div class="row">' +
        names.map((x) => `<button>${x}</button>`).join("") +
        "</div>";
      const buttons = [...c.querySelectorAll("button")];
      function select(j) {
        buttons.forEach((b, i) => {
          b.classList.toggle("active", i === j);
          b.setAttribute("aria-pressed", i === j);
        });
        run(j);
      }
      buttons.forEach((b, i) => (b.onclick = () => select(i)));
      select(initial);
    }
    if (n === 0) {
      choices(["Training", "Inference"], (j) => {
        v.innerHTML = j
          ? flow(
              table(["Sq ft", "Area"], [flat]),
              box("predict · closest sale", "1,000 sq ft · Clifton"),
              box("Estimate", price(flat) + " million PKR"),
            )
          : flow(
              table(
                ["Sq ft", "Area", "Million PKR"],
                raw.map(([x, a, p]) => [x ?? "Blank", a, p]),
              ),
              box("fit · learn from 5 answers", "Fitted pipeline"),
            );
        o.textContent = j
          ? "The visitor supplies no price. We copy the nearest sale’s price without fitting again."
          : "The last column contains the answers we learn from.";
      });
      code.textContent =
        base +
        "\n# Predict without giving away a price.\nprint(pipeline.predict(home)[0])";
    } else if (n === 1) {
      choices(["Model alone", "Whole pipeline"], (j) => {
        v.innerHTML = flow(
          box("Raw listing", "1,050 · Clifton"),
          j
            ? box("Scaled size · Clifton · Gulshan", display(flat))
            : box("Missing preparation", "Two fields including text", false),
          j
            ? box("Nearest neighbour", "25 million PKR")
            : box("Cannot predict", "Expected 3 numbers", false),
        );
        o.textContent = j
          ? "(1,050 − 800) ÷ 600 ≈ 0.417. Clifton turns on the first area flag."
          : "Saving only the final model leaves the app without the rules to create those three numbers.";
      });
      code.textContent =
        base +
        `
# Inspect the numbers the final step needs.
prepared = pipeline["prepare"].transform(home)
print(prepared)
print(pipeline["price"].predict(prepared))
# The complete pipeline takes the raw home directly.
print(pipeline.predict(home))`;
    } else if (n === 2) {
      let step = 0;
      c.innerHTML = '<button class="primary" id="advance"></button>';
      function paint() {
        v.innerHTML = flow(
          '<div class="pipeSplit">' +
            box(
              "Python memory",
              step === 2
                ? "Empty"
                : step < 2
                  ? "Fitted pipeline"
                  : "Restored pipeline",
              step !== 2,
            ) +
            box("Disk", step ? "practice.joblib" : "No file", step > 0) +
            "</div>",
          box(
            "Operation",
            [
              "fit completed",
              "joblib.dump",
              "Session ended",
              "joblib.load",
              "predict",
            ][step],
          ),
          box(
            "1,050 · Clifton",
            step === 4 ? "25 million PKR" : "Waiting for prediction",
            step === 4,
          ),
        );
        $("advance").textContent = [
          "1 · Save file",
          "2 · Close Python",
          "3 · Load in new Python",
          "4 · Predict",
          "Replay ↺",
        ][step];
        o.textContent = [
          "So far, closing Python would lose the fitted pipeline.",
          "There are now two copies. Close the session.",
          "The file is still here. Load it without reading the CSV.",
          "Ready to predict. We did not call fit again.",
          "The estimate matches Chapter 10. No retraining was needed.",
        ][step];
      }
      $("advance").onclick = () => {
        step = (step + 1) % 5;
        paint();
      };
      paint();
      code.textContent =
        base +
        `
import joblib
from pathlib import Path

path = Path("artifacts/practice.joblib")
path.parent.mkdir(exist_ok=True)
joblib.dump(pipeline, path)  # Save all fitted steps.
del pipeline  # Remove our in-memory reference.
restored = joblib.load(path)  # Only our trusted file.
print(restored.predict(home))`;
    } else if (n === 3) {
      const homes = [flat, [1200, "Gulshan"], [1400, "Clifton"]];
      let count = 0;
      choices(
        homes.map((r) => r.join(" · ")),
        (j) => {
          const r = homes[j];
          if (r) count++;
          v.innerHTML = flow(
            box("Training runs · loads · predictions", "1 · 1 · " + count),
            box("Prepared numbers", r ? display(r) : "Pick a home", !!r),
            box(
              "Estimated price",
              r ? price(r) + " million PKR" : "Waiting",
              !!r,
            ),
          );
          o.textContent = r
            ? "Request " + count + " used the same loaded pipeline."
            : "The practice file is already loaded.";
          code.textContent = `# Run 01_train_and_save.py first.
import joblib
import pandas as pd

pipeline = joblib.load("artifacts/practice.joblib")
# Each visitor sends a fresh row.
for size, area in ${JSON.stringify(homes)}:
    row = pd.DataFrame([{"sqft": size, "area": area}])
    print(pipeline.predict(row)[0])`;
        },
        -1,
      );
    } else if (n === 4) {
      choices(["Clifton · 1,050", "Gulshan · 1,050", "PECHS · 950"], (j) => {
        const home = {
          ...valid,
          sqft: j === 2 ? 950 : 1050,
          area: ["Clifton", "Gulshan", "PECHS"][j],
        };
        const response = {
          estimate_million_pkr: [24.667, 17.333, 19][j],
          model_version: "homes-v1",
        };
        v.innerHTML =
          box("Streamlit → FastAPI", "POST /predict") +
          sample(home) +
          '<button id="send" class="primary">Send request →</button><div id="reply"></div>';
        o.textContent =
          "Streamlit sends three fields. No price travels with them.";
        $("send").onclick = () => {
          $("reply").innerHTML = sample(response);
          o.textContent =
            "HTTP 200 · The server returned " +
            response.estimate_million_pkr +
            " million PKR.";
        };
        code.textContent = `# Start the lab server first.
import httpx2 as httpx

home = ${JSON.stringify(home)}
# Send a JSON object to the prediction route.
reply = httpx.post("http://127.0.0.1:8000/predict", json=home)
print(reply.status_code, reply.json())`;
      });
    } else if (n === 5) {
      const cases = [
        ["Valid", valid, ""],
        ["Negative", { ...valid, sqft: -50 }, "sqft must be at least 800"],
        ["Quoted", { ...valid, sqft: "1050" }, "sqft must be an integer"],
        ["Missing", { sqft: 1050, area: "Clifton" }, "bedrooms is required"],
        [
          "Area",
          { ...valid, area: "Downtown" },
          "Choose Clifton, Gulshan or PECHS",
        ],
        ["Extra", { ...valid, price_m: 25 }, "Remove price_m"],
      ];
      choices(
        cases.map((x) => x[0]),
        (j) => {
          const [, home, error] = cases[j];
          v.innerHTML = flow(
            sample(home),
            box("Pydantic", error || "All checks passed", !error),
            box(
              error ? "HTTP 422" : "HTTP 200",
              error ? "Model skipped" : "24.667 million PKR",
              !error,
            ),
          );
          o.textContent = error
            ? "Fix the request and send it again. The model received no row."
            : "Validated input reaches predict once.";
          code.textContent = `from api import Home
from pydantic import ValidationError

# Test the same rules without starting a server.
try:
    print(Home.model_validate(${JSON.stringify(home)}))
except ValidationError as error:
    print(error)`;
        },
      );
    } else {
      $("story").insertAdjacentHTML(
        "beforeend",
        '<p><a href="../../week3/day2/11_model_inference/README.md">Open the PricePoint lab ↗</a></p>',
      );
      const order = [
        "Train and save",
        "Load at startup",
        "Validate request",
        "Predict",
        "Return JSON",
      ];
      let k = 0;
      c.innerHTML =
        '<div class="row">' +
        [2, 4, 0, 3, 1]
          .map((i) => `<button data-pos="${i}">${order[i]}</button>`)
          .join("") +
        "</div>";
      const paint = () => {
        v.innerHTML = order
          .map((x, i) =>
            box(
              [
                "Offline",
                "Server starts",
                "Visitor sends a home",
                "Fitted pipeline",
                "Streamlit receives",
              ][i],
              i < k ? x : "?",
              i < k,
            ),
          )
          .join("");
        o.textContent =
          k === 5
            ? "Ready for PricePoint! The next visitor starts at validation."
            : k + " of 5 · Choose the next step.";
      };
      c.onclick = (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        if (+b.dataset.pos !== k) {
          o.textContent = [
            "First we need a fitted file.",
            "Read the file once before visitors arrive.",
            "Check the fields before using them.",
            "Calculate the estimate before sending it.",
            "Send the answer back.",
          ][k];
          return;
        }
        b.disabled = true;
        k++;
        paint();
      };
      paint();
      code.textContent = `# Run 03_train_api.py first.
from fastapi.testclient import TestClient
from api import app

# Entering this block starts the app and loads the file.
with TestClient(app) as client:
    home = ${JSON.stringify(valid)}
    print(client.post("/predict", json=home).json())
    home["sqft"] = -50
    print(client.post("/predict", json=home).status_code)`;
    }
  }
  return { lessons, open };
})();
