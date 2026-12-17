// Small examples first, then fitted scikit-learn trees from export_playground.py.
const forest = (() => {
  const lessons = [
    [
      "One tree",
      "Can one home change the answer?",
      "In Chapter 4, a decision tree learned questions from examples. Let’s give it just one question. Can we use floor area to decide whether to call about a home with a PKR 20 million budget?",
      "Here the last affordable home is 1,000 sq ft and the first expensive one is 1,200. Our tree puts its cutoff halfway between them. That works perfectly for these six homes.",
      "Remove C from training. Watch what happens to the same 1,050 sq ft home. The new home didn’t change. Why did the answer flip?",
      "One question · six past homes",
      "Find the midpoint",
    ],
    [
      "Samples",
      "What if we trained several trees?",
      "A <b>random forest</b> combines many decision trees. If a few trees make different mistakes, combining their answers can make the prediction less sensitive to one training example. Copying one tree would repeat its mistakes.",
      "First, give each tree a different practice set. Imagine six letter cards in a bag. Draw a card, write down its letter and put it back. Draw six times. A letter can appear twice or be absent. This is a <b>bootstrap sample</b>.",
      "Draw one card at a time or finish the sample in one go. Compare two samples. Check the size cutoff each sample produces.",
      "Build a training sample",
      "Draw with replacement",
    ],
    [
      "Clues",
      "Why do trees ask different questions?",
      "Imagine every tree always chose size first. Even with different samples, they might make the same mistake. A forest also varies which <b>features</b>, or clues, each tree can consider.",
      "At each split, the tree gets a random selection of clues. It still looks for a good cutoff using the training answers, just as we did with Gini. At the next split it gets another selection.",
      "Keep all six homes fixed. Give a one-question tree either size or distance to the centre. Compare the answers for a 1,050 sq ft home 6 km away.",
      "Same homes · different clues",
      "Try each question",
    ],
    [
      "Votes",
      "How do five trees decide?",
      "Each row is a small tree. Read its training letters and its learned question. Every tree sees the same new home. Here a Yes means Call. A No means Skip.",
      "<b>Majority voting</b> counts one vote per tree. With five trees, three votes are enough. A single wrong vote can be outvoted. If most trees share the same mistake, the group can still be wrong.",
      "Start at 1,050 sq ft and 6 km. Count the votes before revealing the result. Change one clue and see which votes move.",
      "Five trees · one new home",
      "Count the votes",
    ],
    [
      "Shares",
      "Does every Yes mean the same thing?",
      "Real trees can end at a leaf with mixed answers. If three of five training examples at a leaf fit, its Yes share is 3 ÷ 5 = 60%. A leaf with five of five gives 100%. Both vote Yes if we only count labels.",
      "Scikit-learn’s random forest <b>averages the Yes shares</b>. This is called soft voting. In these examples a mean above 50% means Call. At exactly 50%, class 0 (Skip) comes first and wins the tie.",
      "Start with 60%, 60% and 0%. Two trees say Call. What does the average say? Raise the last share to 40% and compare again.",
      "Count labels or average shares?",
      "Compare the two votes",
    ],
    [
      "Inspect",
      "Look inside a trained forest",
      "Meet <b>HomeVote</b>. Python trained these trees on 72 fictional homes. Each tree drew 72 rows with replacement. We allow up to three questions per path, with one randomly selected candidate feature at each split.",
      "The three clues are floor area, distance to the centre and building age. Follow one tree’s path. Its final share contributes just one part of the forest average. A share describes the examples that reached a leaf. The new home’s actual price is still unknown.",
      "Select different trees. Which starts with building age? Change the age and watch which trees change their answers.",
      "HomeVote · inspect five trees",
      "Average these five shares",
    ],
    [
      "Project",
      "Do more trees always help?",
      "Test the idea from Chapter 5 on 20 validation homes. Compare an ordinary decision tree with a forest trained from the same pool of examples. The ordinary tree can consider all three clues at every split.",
      "We use <b>F1</b> to balance worthwhile calls and finding affordable homes. More trees can smooth out individual mistakes. They also take more work to train and cannot fix clues that mislead every tree.",
      "Try 3, 5, 9 and 15 trees. Which would you take to the final test? Open the lab and build HomeVote to check your choice on 20 fresh homes.",
      "HomeVote · validation round",
      "Check validation F1",
    ],
  ];
  const houses = [
    [600, 14, 1],
    [800, 10, 1],
    [1000, 12, 1],
    [1200, 4, 0],
    [1400, 6, 0],
    [1600, 8, 0],
  ];
  const ids = "ABCDEF";
  const samples = ["BFAEAB", "CACCDF", "ABABCF", "EDAECE", "DCECDF"];
  const features = [0, 1, 1, 0, 0];
  const label = (p) => (p > 0.5 ? "Call" : "Skip");
  const percent = (p) => +(100 * p).toFixed(1) + "%";
  const average = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const names = ["Size", "Distance", "Age"];
  const units = ["sq ft", "km", "years"];
  const select = (id, list, active) =>
    '<div class="row" id="' +
    id +
    '">' +
    list
      .map(
        (name, k) =>
          `<button aria-pressed="${k === active}" class="${k === active ? "active" : ""}">${name}</button>`,
      )
      .join("") +
    "</div>";
  function stump(sample, f, home) {
    const rows = [...sample].map((key) => houses[ids.indexOf(key)]);
    const fits = rows.filter((r) => r[2]).map((r) => r[f]),
      over = rows.filter((r) => !r[2]).map((r) => r[f]);
    // These six example homes separate perfectly on either axis.
    const edge = f ? Math.min(...fits) : Math.max(...fits);
    const other = f ? Math.max(...over) : Math.min(...over);
    const limit = (edge + other) / 2;
    return {
      edge,
      other,
      limit,
      question: `${names[f]} ${f ? ">" : "≤"} ${limit} ${units[f]}?`,
      vote: Number(f ? home[f] > limit : home[f] <= limit),
    };
  }
  function trace(node, home) {
    const path = [];
    while (Array.isArray(node)) {
      const [f, t, left, right] = node,
        yes = home[f] <= t;
      path.push(
        `${names[f]} ${home[f]} ≤ ${t} ${units[f]}? <b>${yes ? "Yes" : "No"}</b>`,
      );
      node = yes ? left : right;
    }
    return { path, p: node };
  }
  function test(group) {
    const votes = homeVoteData.validation.map((row) =>
      Number(average(group.map((t) => trace(t, row).p)) > 0.5),
    );
    const actual = homeVoteData.validation.map((r) => r[3]);
    const good = votes.filter((y, j) => y && actual[j]).length;
    const alarms = votes.reduce((s, v) => s + v, 0) - good;
    const misses = actual.reduce((s, v) => s + v, 0) - good;
    return {
      good,
      alarms,
      misses,
      f1: (2 * good) / (2 * good + alarms + misses),
    };
  }
  function open(n) {
    const v = $("visual"),
      c = $("controls"),
      o = $("out"),
      code = $("code");
    let selected = 0,
      sample = "",
      last = "",
      revealed = false;
    const sizes =
      slider("sq", "Size · sq ft", 600, 1800, 1050, 50) +
      slider("km", "Distance · km", 1, 18, 6);
    if (n === 3)
      c.innerHTML =
        sizes + '<button class="primary" id="reveal">Reveal majority</button>';
    if (n === 4)
      c.innerHTML = [60, 60, 0]
        .map((p, j) =>
          slider("share" + j, "Tree " + (j + 1) + " · Yes %", 0, 100, p, 5),
        )
        .join("");
    if (n === 5)
      c.innerHTML = sizes + slider("age", "Building age · years", 0, 25, 10);
    if (n === 5)
      $("story").insertAdjacentHTML(
        "beforeend",
        "<details><summary>Why did the answer change from five votes?</summary><p>Our first five trees used six homes and one question each. These trees learned from a larger set with a third clue, building age. They can also ask follow-up questions. Here Yes on a branch means the comparison is true. Only the leaf gives the share of affordable homes.</p></details>",
      );
    if (n === 6)
      $("story").insertAdjacentHTML(
        "beforeend",
        '<a href="../../week3/day1/06_random_forest/README.md">Open HomeVote lab ↗</a>',
      );
    function draw() {
      c.querySelectorAll("input").forEach(
        (el) => ($(el.id + "V").value = el.value),
      );
      if (n === 0 || n === 2) {
        const letters = n === 0 && selected ? "ABDEF" : ids,
          f = n === 2 ? selected : 0;
        const model = stump(letters, f, [1050, 6]);
        v.innerHTML = table(
          n === 0
            ? ["Home", "Sq ft", "Fits?"]
            : ["Home", "Sq ft", "Km", "Fits?"],
          [...letters].map((key) => {
            const [s, d, y] = houses[ids.indexOf(key)];
            return [key, s, ...(n === 2 ? [d] : []), y ? "Yes" : "No"];
          }),
        );
        c.innerHTML = select(
          "switch",
          n === 0 ? ["All six", "Remove C"] : ["Size only", "Distance only"],
          selected,
        );
        o.innerHTML = `Cutoff = (${model.edge} + ${model.other}) ÷ 2 = <b>${model.limit} ${units[f]}</b><br>${model.question} ${f ? 6 : 1050} → <b>${label(model.vote)}</b>`;
        code.textContent = `# Midway between the closest opposite labels
cutoff = (${model.edge} + ${model.other}) / 2
call = ${f ? "6 >" : "1050 <="} cutoff
print("Call" if call else "Skip")`;
      }
      if (n === 1) {
        const cards = (s) =>
          '<div class="bag">' +
          [...s.padEnd(6, "·")].map((k) => "<b>" + k + "</b>").join("") +
          "</div>";
        const missing = [...ids].filter((k) => !sample.includes(k));
        v.innerHTML =
          "<b>Available after every draw</b>" +
          cards(ids) +
          "<b>This tree · " +
          sample.length +
          " of 6</b>" +
          cards(sample) +
          (last ? "<b>Previous tree</b>" + cards(last) : "");
        c.innerHTML =
          '<div class="row"><button id="draw" ' +
          (sample.length === 6 ? "disabled" : "") +
          '>Draw one</button><button id="fill" ' +
          (sample.length === 6 ? "disabled" : "") +
          '>Finish sample</button><button id="another" ' +
          (sample.length === 6 ? "" : "disabled") +
          ">Next tree</button></div>";
        o.innerHTML = sample
          ? `<b>${new Set(sample).size} distinct homes</b> · ${sample.length - new Set(sample).size} repeated draws<br>${sample.length === 6 ? "Left out" : "Still unseen"} · ${missing.join(", ") || "None"}`
          : "A home can appear again immediately. Only training homes go in the bag.";
        if (sample.length === 6) {
          const hasYes = /[ABC]/.test(sample),
            hasNo = /[DEF]/.test(sample);
          if (hasYes && hasNo) {
            const q = stump(sample, 0, [1050, 6]);
            o.innerHTML +=
              "<br>Size tree · " +
              q.question +
              " At 1,050 sq ft → <b>" +
              label(q.vote) +
              "</b>";
          } else
            o.innerHTML +=
              "<br>Only one label was drawn. No split is needed. This tree always says <b>" +
              (hasYes ? "Call" : "Skip") +
              "</b>.";
        }
        code.textContent = `from random import choices
# Draw six times with replacement.
sample = choices("ABCDEF", k=6)
print(sample)
# A set keeps each letter once.
print(len(set(sample)))`;
      }
      if (n === 3) {
        const home = [+$("sq").value, +$("km").value];
        const models = samples.map((s, j) => stump(s, features[j], home));
        const votes = models.map((t) => t.vote),
          yes = votes.reduce((a, b) => a + b, 0);
        v.innerHTML =
          '<div class="audit">' +
          table(
            ["Tree", "Sample", "Call if", "Vote"],
            models.map((t, j) => [
              j + 1,
              samples[j],
              t.question.slice(0, -1),
              label(t.vote),
            ]),
          ) +
          "</div>";
        v.innerHTML +=
          '<div class="ballot">' +
          votes
            .map(
              (vote, j) =>
                '<div class="' +
                (vote ? "yesVote" : "noVote") +
                '"><span>Tree ' +
                (j + 1) +
                "</span><b>" +
                label(vote) +
                "</b></div>",
            )
            .join("") +
          "</div>";
        $("reveal").textContent = revealed
          ? "Hide majority"
          : "Reveal majority";
        o.innerHTML = revealed
          ? `<b>${yes} Call · ${5 - yes} Skip → ${label(yes / 5)}</b><br>These small trees have pure leaves, so averaging their shares gives the same result.`
          : "How many trees say Call? Each letter is one training draw.";
        code.textContent = `# 1 means Call, 0 means Skip
votes = [${votes.join(", ")}]
print("Call" if sum(votes) > len(votes)/2 else "Skip")`;
      }
      if (n === 4) {
        const shares = [0, 1, 2].map((j) => +$("share" + j).value);
        const yes = shares.filter((p) => p > 50).length,
          p = average(shares) / 100;
        v.innerHTML = table(
          ["Tree", "Yes share", "Label"],
          shares.map((x, j) => [j + 1, x + "%", label(x / 100)]),
        );
        v.innerHTML +=
          '<div class="voteMeter"><div style="width:' +
          percent(p) +
          '"></div><span></span></div><div class="legend">Average Yes share · centre line is 50%</div>';
        o.innerHTML = `Label vote · ${yes} of 3 say Call → <b>${label(yes / 3)}</b><br>Average · (${shares.join(" + ")}) ÷ 3 = ${percent(p)} → <b>${label(p)}</b>`;
        code.textContent = `# Use percentages for easier arithmetic.
shares = [${shares.join(", ")}]
print(sum(x > 50 for x in shares), "Call votes")
print("Call" if sum(shares)/3 > 50 else "Skip")`;
      }
      if (n === 5) {
        const home = ["sq", "km", "age"].map((key) => +$(key).value);
        const details = homeVoteData.trees
            .slice(0, 5)
            .map((t) => trace(t, home)),
          shares = details.map((t) => t.p),
          p = average(shares);
        v.innerHTML =
          select(
            "pickTree",
            shares.map((x, j) => "T" + (j + 1) + " · " + percent(x)),
            selected,
          ) +
          '<div class="pathCard"><b>Tree ' +
          (selected + 1) +
          "</b><ol>" +
          details[selected].path.map((q) => "<li>" + q + "</li>").join("") +
          "</ol>Leaf · " +
          percent(shares[selected]) +
          " Yes</div>";
        o.innerHTML = `<b>Average of five · ${percent(p)} → ${label(p)}</b><br>Each tree contributes one fifth. We average before rounding.`;
        code.textContent = `# Shares from the five selected leaves
shares = [${shares.join(", ")}]
score = sum(shares) / len(shares)
print(score, "Call" if score > 0.5 else "Skip")`;
      }
      if (n === 6) {
        const count = [3, 5, 9, 15][selected];
        const single = test([homeVoteData.single]),
          group = test(homeVoteData.trees.slice(0, count));
        v.innerHTML = table(
          ["Validation", "Single tree", "Forest · " + count],
          [
            ["Good calls", "good"],
            ["False alarms", "alarms"],
            ["Misses", "misses"],
          ]
            .map(([name, k]) => [name, single[k], group[k]])
            .concat([["F1", percent(single.f1), percent(group.f1)]]),
        );
        v.querySelector("tbody tr:last-child").className = "highlight";
        c.innerHTML = select(
          "sizeChoice",
          [3, 5, 9, 15].map((k) => k + " trees"),
          selected,
        );
        o.innerHTML = `<b>${group.f1 > single.f1 ? "Forest leads" : group.f1 < single.f1 ? "Single tree leads" : "Tie"} on these homes.</b> Forest F1 = ${2 * group.good} ÷ (${2 * group.good} + ${group.alarms} + ${group.misses}) = ${percent(group.f1)}.`;
        code.textContent = `# Reuse Chapter 5's F1 calculation.
def f1(good, alarms, misses):
    return 2*good / (2*good + alarms + misses)
print("Tree", f1(${single.good}, ${single.alarms}, ${single.misses}))
print("Forest", f1(${group.good}, ${group.alarms}, ${group.misses}))`;
      }
    }
    function click(event) {
      const btn = event.target.closest("button");
      if (!btn || btn.disabled) return;
      if (btn.id === "draw" || btn.id === "fill") {
        const take = btn.id === "draw" ? 1 : 6 - sample.length;
        for (let j = 0; j < take; j++)
          sample += ids[Math.floor(Math.random() * 6)];
      } else if (btn.id === "another") {
        last = sample;
        sample = "";
      } else if (btn.id === "reveal") revealed = !revealed;
      else selected = [...btn.parentElement.children].indexOf(btn);
      const target = btn.id
        ? "#" + btn.id
        : "#" +
          btn.parentElement.id +
          " button:nth-child(" +
          (selected + 1) +
          ")";
      draw();
      if (!btn.isConnected)
        document.querySelector(target)?.focus({ preventScroll: true });
    }
    c.onclick = v.onclick = click;
    c.oninput = draw;
    draw();
  }
  return { lessons, open };
})();
