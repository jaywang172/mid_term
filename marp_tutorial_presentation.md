---
marp: true
paginate: true
theme: gaia
size: 16:9
style: |
  section {
    font-family: "Noto Serif TC", "PingFang TC", "Microsoft JhengHei", serif;
    line-height: 1.45;
    font-size: 30px;
  }
  h1, h2, h3 {
    color: #003366;
  }
  code {
    font-size: 0.85em;
  }
  pre code {
    font-size: 0.72em;
    line-height: 1.35;
  }
  strong {
    color: #8C1515;
  }
---

# Marp 教學
## Markdown + VS Code 快速做簡報

- 輸出格式：PPTX / PDF / PNG / JPEG
- 核心工具：VS Code + Marp for VS Code
- 目標：減少排版時間，專注內容與講稿

---

# 1. 為什麼選 Marp

- 以 Markdown 寫簡報，接近「寫文件」流程
- 在 VS Code 內可見即所得，預覽即時
- 不需先開 Office，就能產出正式簡報
- 適合技術報告、課堂簡報、會議簡報

**關鍵價值：用鍵盤完成大部分工作**

---

# Marp 與其他方案比較

| 方案 | 優點 | 可能門檻 |
|---|---|---|
| Marp | 上手快、VS Code 整合佳 | 版面自由度低於手動拉版 |
| Pandoc | 功能強、格式多 | 常需命令列操作 |
| reveal.js | 網頁效果彈性大 | 需較多 HTML/JS 能力 |

**結論：Marp 在「效率」與「可維護性」之間平衡最好。**

---

# 2. 安裝與啟用

1. 安裝 Visual Studio Code
2. 在擴充套件搜尋 `Marp for VS Code`
3. 新增 `*.md` 檔案
4. 加入 FrontMatter 啟用 Marp

```yaml
---
marp: true
paginate: true
---
```

---

# 3. 建議專案結構

```text
MyReport/
├── images/
│   ├── a.jpg
│   └── b.jpg
├── videos/
│   └── demo.mp4
└── index.md
```

- 一份簡報一個資料夾
- `index.md` 為簡報原始碼
- 圖片/影片素材與簡報同層管理

---

# 為何要保留 Markdown 原始碼

- Marp 匯出 `.pptx` 後通常**不可逆**
- 後續修訂仍以 `.md` 為主
- 備份分享時，整個資料夾壓縮成 zip 最安全

**原則：把簡報當程式碼管理，可用 Git 追蹤版本。**

---

# 4. Marp 基本操作

- 用 `---` 分隔每一頁投影片
- 右上角開啟 Marp 預覽
- 由 Marp 功能選單匯出簡報

```md
# 第一頁

重點內容

---

# 第二頁

更多內容
```

---

# 匯出格式建議

- `.pdf`：排版穩定，適合封存與提交
- `.pptx`：可再編修，但回轉 Markdown 不便
- `.png` / `.jpeg`：通常輸出第一張

**建議流程：Markdown 編輯 -> Marp 預覽 -> 匯出 PDF/PPTX**

---

# 5. 常用排版語法

- 標題：`#`、`##`、`###`
- 換行：行尾加 `\`
- 註解與備忘：`<!-- -->`
- 插入圖片：`![](images/a.jpg)`

```md
# 標題
## 子標題

這是第一行。\
這是第二行。

<!-- 這段不顯示於投影片 -->
```

---

# 圖片布局技巧（Marp 擴充）

```md
![bg right fit](images/a.jpg)
```
- 圖片靠右並自動適配

```md
![bg blur:20px brightness:1.6](images/a.jpg)
```
- 背景圖 + 模糊 + 亮度調整

**重點：用圖片語法控制版面，而不是拖曳元件。**

---

# 全域主題與 CSS

```yaml
---
marp: true
paginate: true
theme: gaia
style: |
  img {
    display: block;
    margin-left: auto;
    margin-right: auto;
  }
---
```

- 可統一字型、行距、色彩
- 一次改樣式，全簡報同步更新

---

# 字型設定範例

```yaml
---
marp: true
paginate: true
theme: gaia
style: |
  h1 {
    font-family: "Noto Serif TC";
    font-weight: 200;
  }
  section {
    font-family: "Noto Serif TC";
    font-weight: 200;
  }
---
```

```html
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+TC:wght@200..900&display=swap">
```

---

# 單頁指令（Directives）

- 用註解控制單張投影片行為
- 常見：某一頁不顯示頁碼

```md
# 第一頁

---

<!-- paginate: false -->
# 第二頁（無頁碼）

---

# 第三頁（恢復頁碼）
```

---

# 6. 啟用 HTML 與 Mermaid

在 VS Code `settings.json` 設定：

```json
{
  "markdown.marp.html": "all"
}
```

預覽時允許不安全內容，才能載入外部 script/iframe。

---

# Mermaid 載入與語法範例

```html
<script type="module">
import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
mermaid.initialize({ startOnLoad: true });
window.addEventListener('vscode.markdown.updateContent', function() { mermaid.init() });
</script>
```

```html
<pre class="mermaid">
graph LR;
  A --> B --> C
</pre>
```

---

# 實作建議與結語

- 先寫內容再修樣式，不要先追求花俏
- 每頁只放一個重點，投影片節奏更清楚
- 匯出前務必檢查字型與圖片路徑

**Marp 的核心價值：把簡報製作流程「工程化」，提高產出效率。**
