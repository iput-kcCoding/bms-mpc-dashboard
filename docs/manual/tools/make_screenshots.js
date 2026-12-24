// Screenshots for the manual. Start the dashboard with
//   bms-mpc-dashboard --port 8050
// and run: node tools/make_screenshots.js   (needs Playwright with Chromium)
const { chromium } = require("playwright");
const out = "screenshots/";
const url = process.env.URL || "http://127.0.0.1:8050";
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 2 });
  const pick = async (id, text) => {
    await page.click("#" + id);
    await page.waitForTimeout(400);
    await page.getByRole("option", { name: text }).click();
    await page.waitForTimeout(700);
  };
  const waitMinutes = (minutes) =>
    page.waitForFunction((m) => {
      const cell = document.querySelector(".samples tbody td");
      return cell && parseFloat(cell.textContent) >= m;
    }, minutes, { timeout: 90000, polling: 200 });
  const boxes = async (name, selectors) => {
    const result = {};
    for (const s of selectors) result[s] = await page.locator(s).first().boundingBox();
    console.log(name, JSON.stringify(result));
  };
  const headerShot = (file) => page.screenshot({ path: out + file, clip: { x: 8, y: 6, width: 1344, height: 54 } });
  const card = (n) => page.locator(".charts .card").nth(n);
  const names = ["soc", "current", "voltage", "temperature", "deviation", "resistance", "solver", "controller"];

  await page.goto(url);
  await page.waitForTimeout(2500);
  await page.click("#restart");
  await pick("speed", "200×");
  await waitMinutes(56);
  await page.click("#run");
  await page.mouse.move(5, 5);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: out + "overview.png", fullPage: true });
  await boxes("overview", ["header", ".controls", ".tiles", ".charts", "details"]);
  await headerShot("header.png");
  await page.locator(".controls").screenshot({ path: out + "controls.png" });
  await page.locator(".tiles").screenshot({ path: out + "tiles.png" });
  for (let i = 0; i < 8; i++) await card(i).screenshot({ path: `${out}card_${names[i]}.png` });
  await page.click("details summary");
  await page.waitForTimeout(500);
  await page.locator("details").screenshot({ path: out + "table.png" });
  await page.click("details summary");
  await page.click("#theme");
  await page.waitForTimeout(1500);
  await page.screenshot({ path: out + "dark.png" });
  await page.click("#theme");

  // Tutorials: fast charge, temperature limit, weak cell.
  await pick("scenario", "Fast charge");
  await pick("window", "Whole run");
  await page.click("#run");
  await waitMinutes(8);
  await page.getByText("Cell 5 at 180% resistance").click();
  await page.locator("#temperature-max [role=slider]").focus();
  for (let i = 0; i < 7; i++) await page.keyboard.press("ArrowLeft");
  await page.locator("h1").click();
  await waitMinutes(40);
  await page.click("#run");
  await page.mouse.move(5, 5);
  await page.waitForTimeout(1500);
  await page.locator(".controls").screenshot({ path: out + "fault_controls.png" });
  await headerShot("fault_header.png");
  for (const i of [1, 3, 4, 5]) await card(i).screenshot({ path: `${out}fault_${names[i]}.png` });
  await browser.close();
})();
