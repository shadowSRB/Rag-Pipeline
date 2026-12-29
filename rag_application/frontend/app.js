
/*
 * KNOWLY - FRONTEND APPLICATION
 * Document upload, selection, management and grounded RAG chat.
 * Includes Markdown and KaTeX rendering.
 */

// ==================================================
// 1. CONFIGURATION
// ==================================================

const API_BASE_URL = "https://knowly-backend-8vby.onrender.com";

let selectedDocumentId = null;
let uploadedDocuments = [];
let pendingUpload = null;


// ==================================================
// 2. CONNECTION STATUS
// ==================================================

function updateConnectionStatus(isConnected, label = null) {
    const statusElement =
        document.getElementById("connectionStatus");

    const indicator =
        document.querySelector(".connection-indicator");

    const statusText =
        label || (isConnected ? "Connected" : "Disconnected");

    if (statusElement) {
        statusElement.textContent = statusText;

        statusElement.classList.toggle(
            "connected",
            Boolean(isConnected)
        );

        statusElement.classList.toggle(
            "disconnected",
            !isConnected
        );
    }

    if (indicator) {
        indicator.classList.toggle(
            "connected",
            Boolean(isConnected)
        );

        indicator.classList.toggle(
            "disconnected",
            !isConnected
        );

        indicator.setAttribute("aria-label", statusText);
    }
}


// ==================================================
// 3. INITIALIZATION
// ==================================================

document.addEventListener("DOMContentLoaded", initializeApp);

async function initializeApp() {

    document.getElementById("uploadForm")
        ?.addEventListener("submit", handleUpload);

    document.getElementById("fileInput")
        ?.addEventListener("change", handleFileSelection);

    document.getElementById("questionForm")
        ?.addEventListener("submit", handleQuestion);

    document.getElementById("documentList")
        ?.addEventListener("click", handleDocumentActions);

    document.getElementById("chatContainer")
        ?.addEventListener("click", handleSuggestionClick);

    await checkBackendConnection();

    await loadDocuments();

    console.log("Knowly initialized successfully.");
}


// ==================================================
// 4. API REQUEST HANDLER
// ==================================================

async function apiRequest(endpoint, options = {}) {

    const normalizedEndpoint = endpoint.startsWith("/")
        ? endpoint
        : `/${endpoint}`;

    const requestURL = `${API_BASE_URL}${normalizedEndpoint}`;

    let response;

    try {

        response = await fetch(requestURL, options);

        // A received HTTP response confirms backend reachability.
        // HTTP 4xx and 5xx are API errors, not network disconnections.

        updateConnectionStatus(true);

    } catch (error) {

        console.error("API connection error:", error);

        updateConnectionStatus(false);

        throw new Error(
            `Backend connection failed: ${error.message}`
        );
    }

    const responseText = await response.text();

    let data = {};

    try {

        data = responseText ? JSON.parse(responseText) : {};

    } catch {

        console.error("Invalid API response:", responseText);

        throw new Error(
            `Invalid server response. HTTP ${response.status}`
        );
    }

    if (!response.ok) {

        const detail = data.detail;

        const message = typeof detail === "string"
            ? detail
            : Array.isArray(detail)
                ? detail.map(item =>
                    item.msg || JSON.stringify(item)
                ).join(", ")
                : detail
                    ? JSON.stringify(detail)
                    : "Request failed.";

        throw new Error(
            `HTTP ${response.status}: ${message}`
        );
    }

    return data;
}


// ==================================================
// 5. BACKEND HEALTH CHECK
// ==================================================

async function checkBackendConnection() {

    updateConnectionStatus(false, "Connecting...");

    try {

        const result = await apiRequest("/health");

        const healthStatus = String(
            result.status || ""
        ).toLowerCase();

        if (healthStatus === "healthy") {

            updateConnectionStatus(true);

            console.log(
                "Knowly backend is healthy:",
                result
            );

            return true;
        }

        // Backend responded but reports degraded health.
        updateConnectionStatus(true, "Degraded");

        console.warn("Backend health:", result);

        return false;

    } catch (error) {

        updateConnectionStatus(false);

        console.error(
            "Backend health check failed:",
            error
        );

        return false;
    }
}


// ==================================================
// 6. FILE SELECTION
// ==================================================

function handleFileSelection(event) {

    const file = event.target.files?.[0];

    if (!file) return;

    showUploadStatus(
        `Selected: ${file.name} (${formatFileSize(file.size)})`,
        "loading"
    );
}


// ==================================================
// 7. DOCUMENT UPLOAD
// ==================================================

async function handleUpload(event) {

    event.preventDefault();

    const fileInput = document.getElementById("fileInput");

    const file = fileInput?.files?.[0];

    if (!file) {

        showUploadStatus(
            "Please select a document first.",
            "error"
        );

        return;
    }

    if (pendingUpload) return;

    const formData = new FormData();

    formData.append("file", file);

    pendingUpload = {
        filename: file.name,
        file_type: file.name.split(".").pop().toUpperCase(),
        file_size: file.size,
        indexing_status: "processing"
    };

    setUploadLoading(true);

    showUploadStatus(
        `Knowly is processing "${file.name}". Please wait...`,
        "loading"
    );

    renderDocuments();

    try {

        const result = await apiRequest("/upload", {
            method: "POST",
            body: formData
        });

        pendingUpload = null;

        const uploadedDocument = result.document || {};

        const ingestion = result.ingestion || {};

        const newDocumentId =
            uploadedDocument.document_id ||
            result.document_id ||
            ingestion.document_id;

        if (newDocumentId) {
            selectedDocumentId = newDocumentId;
        }

        const indexingStatus =
            uploadedDocument.indexing_status ||
            result.indexing_status ||
            ingestion.indexing_status ||
            "unknown";

        if (indexingStatus === "completed") {

            showUploadStatus(
                result.message ||
                "Document uploaded and indexed successfully.",
                "success"
            );

        } else {

            showUploadStatus(
                result.message ||
                `Document processing status: ${indexingStatus}`,
                indexingStatus === "failed"
                    ? "error"
                    : "loading"
            );
        }

        fileInput.value = "";

        await loadDocuments();

    } catch (error) {

        console.error("Upload failed:", error);

        pendingUpload = null;

        showUploadStatus(
            `Upload failed: ${error.message}`,
            "error"
        );

        renderDocuments();

    } finally {

        setUploadLoading(false);
    }
}


// ==================================================
// 8. UPLOAD STATUS
// ==================================================

function setUploadLoading(isLoading) {

    const button = document.getElementById("uploadButton");

    if (!button) return;

    button.disabled = isLoading;

    button.textContent = isLoading
        ? "Processing..."
        : "Upload Document";
}


function showUploadStatus(message, type) {

    const element = document.getElementById("uploadStatus");

    if (!element) return;

    element.textContent = message;

    element.className = `upload-status ${type}`;

    element.style.display = "block";

    element.style.visibility = "visible";

    element.setAttribute("role", "status");

    element.setAttribute("aria-live", "polite");
}


// ==================================================
// 9. LOAD DOCUMENTS
// ==================================================

async function loadDocuments() {

    const documentList =
        document.getElementById("documentList");

    if (!documentList) return;

    documentList.innerHTML =
        '<p class="empty-state">Loading documents...</p>';

    try {

        const result = await apiRequest("/documents");

        uploadedDocuments = result.documents || [];

        if (
            uploadedDocuments.length === 1 &&
            !selectedDocumentId
        ) {
            selectedDocumentId =
                uploadedDocuments[0].document_id;
        }

        if (
            selectedDocumentId &&
            !uploadedDocuments.some(
                doc => doc.document_id === selectedDocumentId
            )
        ) {
            selectedDocumentId = null;
        }

        renderDocuments();

    } catch (error) {

        console.error(
            "Loading documents failed:",
            error
        );

        documentList.innerHTML = `
            <p class="error-message">
                ${escapeHTML(error.message)}
            </p>
        `;
    }
}


// ==================================================
// 10. RENDER DOCUMENTS
// ==================================================

function renderDocuments() {

    const documentList =
        document.getElementById("documentList");

    const documentCount =
        document.getElementById("documentCount");

    if (!documentList) return;

    const documents = [...uploadedDocuments];

    if (pendingUpload) {

        documents.push({
            ...pendingUpload,
            isTemporary: true
        });
    }

    if (documentCount) {
        documentCount.textContent = documents.length;
    }

    if (!documents.length) {

        documentList.innerHTML = `
            <p class="empty-state">
                No documents uploaded yet.
            </p>
        `;

        return;
    }

    documentList.innerHTML = documents.map(doc => {

        const filename = escapeHTML(
            doc.filename || "Document"
        );

        const fileType = escapeHTML(
            doc.file_type || "Document"
        );

        const status = escapeHTML(
            doc.indexing_status || "unknown"
        );

        if (doc.isTemporary) {

            return `
                <div class="document-card processing-card">

                    <div class="document-info">

                        <strong>${filename}</strong>

                        <small>
                            ${fileType} ·
                            ${formatFileSize(doc.file_size)}
                        </small>

                        <div class="processing-status">
                            <span class="processing-spinner"></span>
                            Processing document...
                        </div>

                    </div>

                </div>
            `;
        }

        const id = escapeHTML(doc.document_id);

        const selected =
            doc.document_id === selectedDocumentId;

        return `
            <div class="document-card ${selected ? "selected" : ""}">

                <div class="document-info">

                    <strong>${filename}</strong>

                    <small>
                        ${fileType} ·
                        ${formatFileSize(doc.file_size)}
                    </small>

                    <small>Status: ${status}</small>

                </div>

                <div class="document-actions">

                    <button
                        type="button"
                        class="select-document-button"
                        data-document-id="${id}"
                    >
                        ${selected ? "Selected" : "Select"}
                    </button>

                    <button
                        type="button"
                        class="delete-document-button"
                        data-document-id="${id}"
                    >
                        Delete
                    </button>

                </div>

            </div>
        `;

    }).join("");
}


// ==================================================
// 11. DOCUMENT SELECTION AND DELETION
// ==================================================

async function handleDocumentActions(event) {

    const selectButton = event.target.closest(
        ".select-document-button"
    );

    const deleteButton = event.target.closest(
        ".delete-document-button"
    );

    if (selectButton) {

        selectedDocumentId =
            selectButton.dataset.documentId;

        renderDocuments();

        const selectedDocument = uploadedDocuments.find(
            doc => doc.document_id === selectedDocumentId
        );

        if (selectedDocument) {

            showUploadStatus(
                `Selected document: ${selectedDocument.filename}`,
                "success"
            );
        }

        return;
    }

    if (!deleteButton) return;

    const id = deleteButton.dataset.documentId;

    if (!confirm("Are you sure you want to delete this document?")) {
        return;
    }

    deleteButton.disabled = true;

    deleteButton.textContent = "Deleting...";

    try {

        await apiRequest(
            `/documents/${encodeURIComponent(id)}`,
            { method: "DELETE" }
        );

        if (selectedDocumentId === id) {
            selectedDocumentId = null;
        }

        await loadDocuments();

        showUploadStatus(
            "Document deleted successfully.",
            "success"
        );

    } catch (error) {

        console.error(
            "Document deletion failed:",
            error
        );

        alert(`Deletion failed: ${error.message}`);

        deleteButton.disabled = false;

        deleteButton.textContent = "Delete";
    }
}


// ==================================================
// 12. ASK QUESTION
// ==================================================

async function handleQuestion(event) {

    event.preventDefault();

    const input =
        document.getElementById("questionInput");

    const button =
        document.getElementById("askButton");

    const question = input?.value.trim();

    if (!question) return;

    if (!selectedDocumentId) {

        addChatMessage(
            "Please select a document from the sidebar before asking a question.",
            "assistant error"
        );

        return;
    }

    const selectedDocument = uploadedDocuments.find(
        doc => doc.document_id === selectedDocumentId
    );

    if (!selectedDocument) {

        addChatMessage(
            "The selected document is unavailable. Please select it again.",
            "assistant error"
        );

        return;
    }

    addChatMessage(question, "user");

    input.value = "";

    if (button) {
        button.disabled = true;
        button.textContent = "Thinking...";
    }

    const loadingMessage = addChatMessage(
        `Searching ${selectedDocument.filename} and preparing an answer...`,
        "assistant loading-message"
    );

    try {

        const body = {
            question,
            document_id: selectedDocumentId,
            top_k: 20
        };

        const result = await apiRequest("/ask", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(body)
        });

        loadingMessage?.remove();

        addAnswerMessage(result);

        console.log(
            "Knowly retrieval details:",
            result.retrieval
        );

    } catch (error) {

        console.error(
            "Question answering failed:",
            error
        );

        loadingMessage?.remove();

        addChatMessage(
            `Error: ${error.message}`,
            "assistant error"
        );

    } finally {

        if (button) {
            button.disabled = false;
            button.textContent = "↑";
        }
    }
}


// ==================================================
// 13. CHAT MESSAGE
// ==================================================

function addChatMessage(message, sender) {

    const container =
        document.getElementById("chatContainer");

    if (!container) return null;

    const element = document.createElement("div");

    element.className = `chat-message ${sender}`;

    const content = document.createElement("div");

    content.className = "message-content";

    content.textContent = message;

    element.appendChild(content);

    container.appendChild(element);

    scrollChatToBottom();

    return element;
}


// ==================================================
// 14. AI ANSWER AND SOURCES
// ==================================================

function addAnswerMessage(result) {

    const container =
        document.getElementById("chatContainer");

    if (!container) return;

    const message = document.createElement("div");

    message.className = "chat-message assistant";

    const answer = document.createElement("div");

    answer.className = "message-content markdown-content";

    answer.innerHTML = renderMarkdown(
        result.answer || "No answer was generated."
    );

    message.appendChild(answer);

    renderMath(answer);

    const sources = result.sources || [];

    if (sources.length) {

        const sourceContainer =
            document.createElement("div");

        sourceContainer.className = "source-container";

        const heading = document.createElement("strong");

        heading.textContent = "Sources";

        sourceContainer.appendChild(heading);

        sources.forEach((source, index) => {

            const item = document.createElement("div");

            item.className = "source-item";

            const filename =
                source.filename || "Document";

            const page = source.page_number;

            item.textContent =
                `${index + 1}. ${filename}` +
                (
                    page !== null && page !== undefined
                        ? ` · Page ${page}`
                        : ""
                );

            sourceContainer.appendChild(item);
        });

        message.appendChild(sourceContainer);
    }

    container.appendChild(message);

    scrollChatToBottom();
}


// ==================================================
// 15. MATHEMATICAL EXPRESSION RENDERER
// ==================================================

function renderMath(element) {

    if (typeof window.renderMathInElement !== "function") {

        console.error(
            "KaTeX Auto-render is unavailable. Check KaTeX scripts in index.html."
        );

        return;
    }

    window.renderMathInElement(element, {

        delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "\\(", right: "\\)", display: false }
        ],

        throwOnError: false,

        strict: "ignore",

        trust: false,

        ignoredTags: [
            "script",
            "noscript",
            "style",
            "textarea",
            "pre",
            "code",
            "option"
        ]
    });
}


// ==================================================
// 16. MARKDOWN RENDERER
// ==================================================

function renderMarkdown(markdown) {

    if (!markdown) return "";

    const lines = String(markdown)
        .replace(/\r\n?/g, "\n")
        .split("\n");

    const output = [];

    let paragraph = [];
    let listItems = [];
    let listType = null;
    let tableRows = [];
    let codeLines = [];
    let inCode = false;


    function flushParagraph() {

        if (!paragraph.length) return;

        output.push(
            `<p>${formatInline(paragraph.join(" "))}</p>`
        );

        paragraph = [];
    }


    function flushList() {

        if (!listItems.length) return;

        output.push(
            `<${listType}>${listItems.map(item =>
                `<li>${formatInline(item)}</li>`
            ).join("")}</${listType}>`
        );

        listItems = [];

        listType = null;
    }


    function flushTable() {

        if (!tableRows.length) return;

        const rows = tableRows.filter(row =>
            !row.every(cell => /^:?-{3,}:?$/.test(cell))
        );

        if (!rows.length) {
            tableRows = [];
            return;
        }

        const headers = rows[0];

        let html = `
            <div class="markdown-table-wrapper">
            <table class="markdown-table">
            <thead><tr>
        `;

        headers.forEach(cell => {
            html += `<th>${formatInline(cell)}</th>`;
        });

        html += "</tr></thead><tbody>";

        rows.slice(1).forEach(row => {

            html += "<tr>";

            headers.forEach((_, index) => {

                html += `<td>${formatInline(row[index] || "")}</td>`;
            });

            html += "</tr>";
        });

        html += "</tbody></table></div>";

        output.push(html);

        tableRows = [];
    }


    function isTableRow(line) {

        return line.includes("|") &&
            line.trim().startsWith("|");
    }


    function parseTableRow(line) {

        return line.trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map(cell => cell.trim());
    }


    for (const originalLine of lines) {

        const line = originalLine.trim();

        // Code blocks

        if (line.startsWith("```")) {

            flushParagraph();
            flushList();
            flushTable();

            if (!inCode) {

                inCode = true;
                codeLines = [];

            } else {

                output.push(
                    `<pre><code>${escapeHTML(codeLines.join("\n"))}</code></pre>`
                );

                inCode = false;
                codeLines = [];
            }

            continue;
        }

        if (inCode) {

            codeLines.push(originalLine);

            continue;
        }

        // Empty lines

        if (!line) {

            flushParagraph();
            flushList();
            flushTable();

            continue;
        }

        // Tables

        if (isTableRow(line)) {

            flushParagraph();
            flushList();

            tableRows.push(parseTableRow(line));

            continue;
        }

        flushTable();

        // Headings

        const heading = line.match(/^(#{1,6})\s+(.+)$/);

        if (heading) {

            flushParagraph();
            flushList();

            const level = Math.min(heading[1].length, 4);

            output.push(
                `<h${level}>${formatInline(heading[2])}</h${level}>`
            );

            continue;
        }

        // Horizontal rule

        if (/^([-*_]\s*){3,}$/.test(line)) {

            flushParagraph();
            flushList();

            output.push("<hr>");

            continue;
        }

        // Lists

        const unordered = line.match(/^[-*•]\s+(.+)$/);

        const ordered = line.match(/^\d+[.)]\s+(.+)$/);

        if (unordered || ordered) {

            flushParagraph();

            const type = unordered ? "ul" : "ol";

            if (listType && listType !== type) {
                flushList();
            }

            listType = type;

            listItems.push(
                (unordered || ordered)[1]
            );

            continue;
        }

        flushList();

        paragraph.push(line);
    }

    flushParagraph();
    flushList();
    flushTable();

    if (inCode && codeLines.length) {

        output.push(
            `<pre><code>${escapeHTML(codeLines.join("\n"))}</code></pre>`
        );
    }

    return output.join("");
}


// ==================================================
// 17. INLINE MARKDOWN
// ==================================================

function formatInline(value) {

    let text = escapeHTML(value);

    text = text.replace(
        /`([^`]+)`/g,
        "<code>$1</code>"
    );

    text = text.replace(
        /\*\*(.+?)\*\*/g,
        "<strong>$1</strong>"
    );

    text = text.replace(
        /(?<!\*)\*([^*]+)\*(?!\*)/g,
        "<em>$1</em>"
    );

    return text;
}


// ==================================================
// 18. SUGGESTED QUESTIONS
// ==================================================

function handleSuggestionClick(event) {

    const button = event.target.closest(
        ".suggestion-button"
    );

    if (!button) return;

    const input =
        document.getElementById("questionInput");

    const form =
        document.getElementById("questionForm");

    if (!input || !form) return;

    input.value = button.dataset.question || "";

    form.requestSubmit();
}


// ==================================================
// 19. UTILITY FUNCTIONS
// ==================================================

function formatFileSize(bytes) {

    if (!Number.isFinite(bytes) || bytes < 0) {
        return "Unknown size";
    }

    if (bytes < 1024) {
        return `${bytes} B`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(2)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}


function escapeHTML(value) {

    return String(value).replace(/[&<>"']/g, character => ({

        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"

    })[character]);
}


function scrollChatToBottom() {

    const container =
        document.getElementById("chatContainer");

    if (container) {
        container.scrollTop = container.scrollHeight;
    }
}
