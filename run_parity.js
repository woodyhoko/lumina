const puppeteer = require('puppeteer');
(async () => {
  const browser = await puppeteer.launch();
  const page = await browser.newPage();
  
  page.on('console', msg => console.log('PAGE LOG:', msg.text()));
  
  await page.goto('http://127.0.0.1:8080/tests/parity.html');
  
  try {
    await page.waitForFunction(() => window.__paritySummary !== undefined, { timeout: 60000 });
    const summary = await page.evaluate(() => window.__paritySummary);
    console.log('PARITY SUMMARY:', summary);
  } catch (e) {
    console.error("Timeout waiting for parity summary:", e);
  }
  
  await browser.close();
})();
