const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const resetBtn = document.getElementById("reset-btn");

const chatWindow = document.getElementById("chat-window");
const chatEmpty = document.getElementById("chat-empty");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");

// ---- Load existing documents on page load ----
refreshDocuments();

async function refreshDocuments() {
  try {
    const res = await fetch("/documents");
    const data = await res.json();
    renderDocList(data.documents || []);
  } catch (e) {
    // server may not be up yet; ignore
  }
}

function renderDocList(docs) {
  docList.innerHTML = "";
  if (!docs.length) {
    docList.innerHTML = `<li class="doc-empty">No documents yet</li>`;
    return;
  }
  docs.forEach(name => {
    const li = document.createElement("li");
    li.textContent = name;
    li.title = name;
    docList.appendChild(li);
  });
}

// ---- Upload interactions ----
dropzone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  uploadFiles(Array.from(fileInput.files));
});

["dragenter", "dragover"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add("drag-over"); })
);
["dragleave", "drop"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove("drag-over"); })
);
dropzone.addEventListener("drop", e => {
  const files = Array.from(e.dataTransfer.files).filter(f => f.type === "application/pdf");
  if (files.length) uploadFiles(files);
});

async function uploadFiles(files) {
  if (!files.length) return;
  uploadStatus.textContent = `Indexing ${files.length} file(s)...`;

  const formData = new FormData();
  files.forEach(f => formData.append("files", f));

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      uploadStatus.textContent = data.error || "Upload failed.";
      return;
    }

    const totalChunks = (data.results || []).reduce((sum, r) => sum + (r.chunks_added || 0), 0);
    uploadStatus.textContent = `Indexed ${totalChunks} chunks from ${files.length} file(s).`;
    renderDocList(data.documents || []);
  } catch (e) {
    uploadStatus.textContent = "Could not reach the server.";
  }
}

resetBtn.addEventListener("click", async () => {
  if (!confirm("Clear the entire knowledge base? This removes all indexed documents.")) return;
  await fetch("/reset", { method: "POST" });
  renderDocList([]);
  uploadStatus.textContent = "Knowledge base cleared.";
  chatWindow.innerHTML = "";
  chatWindow.appendChild(chatEmpty);
});

// ---- Chat interactions ----
chatForm.addEventListener("submit", async e => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  chatEmpty.remove();
  addMessage("user", question);
  questionInput.value = "";
  sendBtn.disabled = true;

  const typingEl = addTyping();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    typingEl.remove();

    if (!res.ok) {
      addMessage("bot", data.error || "Something went wrong.", { error: true });
    } else {
      const noContext = !data.sources || data.sources.length === 0;
      addMessage("bot", data.answer, { noContext, sources: data.sources });
    }
  } catch (err) {
    typingEl.remove();
    addMessage("bot", "Could not reach the server. Is app.py running?", { error: true });
  } finally {
    sendBtn.disabled = false;
  }
});

function addMessage(role, text, opts = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;
  if (opts.error) bubble.classList.add("error");
  if (opts.noContext) bubble.classList.add("no-context");
  bubble.textContent = text;

  if (role === "bot" && opts.sources && opts.sources.length) {
    const strip = document.createElement("div");
    strip.className = "citation-strip";
    strip.innerHTML = `<span class="citation-label">Sources</span>`;

    opts.sources.forEach(src => {
      const chip = document.createElement("div");
      chip.className = "citation-chip";
      chip.textContent = `${src.filename} — page ${src.page}`;

      const snippet = document.createElement("div");
      snippet.className = "citation-snippet";
      snippet.textContent = src.snippet;

      chip.addEventListener("click", () => snippet.classList.toggle("open"));

      strip.appendChild(chip);
      strip.appendChild(snippet);
    });

    bubble.appendChild(strip);
  }

  row.appendChild(bubble);
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function addTyping() {
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.innerHTML = `<div class="bubble bot"><div class="typing"><span></span><span></span><span></span></div></div>`;
  chatWindow.appendChild(row);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return row;
}
