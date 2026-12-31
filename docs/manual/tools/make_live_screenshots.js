// Screenshots of the live mode. Start the server with
//   python tools/live_demo.py
// and run, within a minute: node tools/make_live_screenshots.js   (takes 8 minutes)
const { chromium } = require("playwright");
const out = "screenshots/";
const url = process.env.URL || "http://127.0.0.1:8050";
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 2 });
  const headerShot = (file) => page.screenshot({ path: out + file, clip: { x: 8, y: 6, width: 1344, height: 54 } });
  const waitText = (id, text, timeout) =>
    page.waitForFunction(([i, t]) => document.querySelector("#" + i).textContent.includes(t),
      [id, text], { timeout, polling: 200 });
  await page.goto(url);
  await page.waitForTimeout(3000);
  await page.waitForFunction(() => {
    const cell = document.querySelector(".samples tbody td");
    return cell && parseFloat(cell.textContent) >= 6;
  }, null, { timeout: 420000, polling: 500 });
  await page.mouse.move(5, 5);
  await page.waitForTimeout(500);
  await page.screenshot({ path: out + "live_overview.png", clip: { x: 0, y: 0, width: 1360, height: 740 } });
  await headerShot("live_header.png");
  const names = { 4: "deviation", 7: "controller" };
  for (const i in names) {
    await page.locator(".charts .card").nth(i).screenshot({ path: `${out}live_${names[i]}.png` });
  }
  await page.evaluate(() => scrollTo(0, 0));
  await waitText("status", "BMS reports", 90000);
  await headerShot("live_fault.png");
  await waitText("status", "no current sensor", 60000);
  await headerShot("live_warning.png");
  await waitText("status", "No data for", 60000);
  await headerShot("live_stale.png");
  await waitText("message", "Restart", 60000);
  await page.waitForTimeout(500);
  await page.screenshot({ path: out + "live_error.png", clip: { x: 8, y: 6, width: 1344, height: 100 } });
  await browser.close();
})();
