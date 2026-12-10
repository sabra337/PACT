const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const [webapp, input, output, scaleArg] = process.argv.slice(2);
  const scale = Number(scaleArg || 3);
  const xml = fs.readFileSync(input, 'utf8');
  const html = `<!DOCTYPE html><html><head><meta charset="utf-8">
    <link rel="stylesheet" href="file://${path.resolve(webapp)}/mxgraph/css/common.css">
    <style>body{margin:0;background:#fff}</style>
    <script>window.STYLE_PATH='file://${path.resolve(webapp)}/styles';window.SHAPES_PATH='file://${path.resolve(webapp)}/shapes';
      window.STENCIL_PATH='file://${path.resolve(webapp)}/stencils';window.mxImageBasePath='file://${path.resolve(webapp)}/mxgraph/images';
      window.mxBasePath='file://${path.resolve(webapp)}/mxgraph';window.mxLoadResources=false;window.mxLoadStylesheets=false;</script>
    <script src="file://${path.resolve(webapp)}/js/viewer-static.min.js"></script></head>
    <body><div id="graph"></div></body></html>`;
  const tmp = path.join(require('os').tmpdir(), 'drawio_render.html');
  fs.writeFileSync(tmp, html);
  const browser = await chromium.launch({ args: ['--allow-file-access-from-files'] });
  const page = await browser.newPage({ deviceScaleFactor: scale, viewport: { width: 2000, height: 2000 } });
  await page.goto('file://' + tmp);
  const res = await page.evaluate((xmlText) => {
    const doc = mxUtils.parseXml(xmlText);
    let node = doc.documentElement.getElementsByTagName('mxGraphModel')[0];
    if (!node) { node = Editor.extractGraphModel(doc.documentElement, true); }
    const container = document.getElementById('graph');
    const graph = new Graph(container);
    graph.setEnabled(false);
    graph.foldingEnabled = false;
    const codec = new mxCodec(node.ownerDocument); codec.decode(node, graph.getModel());
    window.__dbg = [node.nodeName, Object.keys(graph.getModel().cells).length];
    const b = graph.getGraphBounds();
    const border = 12;
    graph.view.scaleAndTranslate(1, -Math.floor(b.x) + border, -Math.floor(b.y) + border);
    const w = Math.ceil(b.width) + 2 * border, h = Math.ceil(b.height) + 2 * border;
    container.style.width = w + 'px';
    container.style.height = h + 'px';
    const svg = mxUtils.getXml(graph.getSvg('#ffffff', 1, border, false, null, true));
    return { w, h, svg, dbg: window.__dbg };
  }, xml);
  await page.setViewportSize({ width: res.w, height: res.h });
  await page.waitForTimeout(300);
  await page.locator('#graph').screenshot({ path: output });
  fs.writeFileSync(output.replace(/\.png$/, '.svg'), res.svg);
  await browser.close();
  console.log(`${output}: ${res.w}x${res.h} css px at scale ${scale}`, res.dbg);
})().catch((e) => { console.error(e); process.exit(1); });
