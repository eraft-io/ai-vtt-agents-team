/**
 * 任务管理页面前端逻辑
 * - 加载所有视频任务列表（单视频 + 批量）
 * - 支持按状态筛选、关键词搜索
 * - 自动刷新
 * - 查看详情、下载 docx
 */

// ===================== DOM refs =====================
const tasksContainer = document.getElementById("tasks-container");
const filterStatus   = document.getElementById("filter-status");
const filterSearch   = document.getElementById("filter-search");
const btnRefresh     = document.getElementById("btn-refresh-tasks");
const autoRefresh    = document.getElementById("auto-refresh");
const detailOverlay  = document.getElementById("detail-overlay");
const detailPanel    = document.getElementById("detail-panel");
const detailContent  = document.getElementById("detail-content");

const STATUS_LABELS = {
  pending:    "等待中",
  processing: "运行中",
  completed:  "已完成",
  failed:     "失败",
};

const STATUS_CLS = {
  pending:    "st-pending",
  processing: "st-running",
  completed:  "st-completed",
  failed:     "st-failed",
};

let allTasks = [];
let refreshTimer = null;

// ===================== Load Tasks =====================

async function loadTasks() {
  try {
    const resp = await fetch("/api/tasks?limit=100");
    const tasks = await resp.json();
    allTasks = Array.isArray(tasks) ? tasks : [];
    renderTasks();
  } catch (e) {
    tasksContainer.innerHTML = '<div class="task-empty">加载失败: ' + e.message + "</div>";
  }
}

function renderTasks() {
  const statusFilter = filterStatus.value;
  const searchQuery  = filterSearch.value.trim().toLowerCase();

  let filtered = allTasks;

  if (statusFilter) {
    filtered = filtered.filter(t => t.status === statusFilter);
  }

  if (searchQuery) {
    filtered = filtered.filter(t => {
      const name = (t.video_name || "").toLowerCase();
      const path = (t.video_path || "").toLowerCase();
      return name.includes(searchQuery) || path.includes(searchQuery);
    });
  }

  if (filtered.length === 0) {
    tasksContainer.innerHTML = '<div class="task-empty">暂无任务记录</div>';
    return;
  }

  let html = '<table class="tasks-table"><thead><tr>'
    + '<th>状态</th><th>视频名称</th><th>目标语言</th><th>类型</th>'
    + '<th>创建时间</th><th>完成时间</th><th>操作</th>'
    + '</tr></thead><tbody>';

  for (const t of filtered) {
    const stLabel = STATUS_LABELS[t.status] || t.status;
    const stCls   = STATUS_CLS[t.status] || "";
    const name    = t.video_name || "未知";
    const lang    = t.target_language || "-";
    const isSingle = (t.batch_id || "").startsWith("s_");
    const typeLabel = isSingle ? "单视频" : "批量";
    const created  = formatTime(t.created_at);
    const completed = formatTime(t.completed_at);

    let actions = '';
    if (t.status === "completed" && t.output_path) {
      const dlUrl = `/api/download?path=${encodeURIComponent(t.output_path)}`;
      actions += `<a href="${dlUrl}" class="btn btn-sm" download>下载</a> `;
    }
    actions += `<button class="btn btn-sm" onclick="showTaskDetail('${t.task_id}')">详情</button>`;

    html += `<tr>`
      + `<td><span class="st-badge ${stCls}">${stLabel}</span></td>`
      + `<td title="${t.video_path || ''}">${name}</td>`
      + `<td>${lang}</td>`
      + `<td>${typeLabel}</td>`
      + `<td class="task-time">${created}</td>`
      + `<td class="task-time">${completed}</td>`
      + `<td style="white-space: nowrap;">${actions}</td>`
      + `</tr>`;
  }

  html += '</tbody></table>';
  tasksContainer.innerHTML = html;
}

// ===================== Task Detail =====================

async function showTaskDetail(taskId) {
  try {
    const resp = await fetch(`/api/tasks/${taskId}`);
    const data = await resp.json();
    if (data.error) {
      alert(data.error);
      return;
    }
    renderDetail(data);
  } catch (e) {
    alert("查询详情失败: " + e.message);
  }
}

function renderDetail(data) {
  const t = data.task;
  const b = data.batch;
  const stLabel = STATUS_LABELS[t.status] || t.status;
  const stCls   = STATUS_CLS[t.status] || "";

  let html = `<h2>任务详情</h2>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">任务 ID</div>
    <div class="task-detail-value">${t.task_id}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">状态</div>
    <div class="task-detail-value"><span class="st-badge ${stCls}">${stLabel}</span></div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">视频名称</div>
    <div class="task-detail-value">${t.video_name || '-'}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">视频路径</div>
    <div class="task-detail-value">${t.video_path || '-'}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">目标语言</div>
    <div class="task-detail-value">${(b && b.target_language) || '-'}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">创建时间</div>
    <div class="task-detail-value">${formatTime(t.created_at) || '-'}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">开始时间</div>
    <div class="task-detail-value">${formatTime(t.started_at) || '-'}</div>
  </div>`;

  html += `<div class="task-detail-row">
    <div class="task-detail-label">完成时间</div>
    <div class="task-detail-value">${formatTime(t.completed_at) || '-'}</div>
  </div>`;

  if (t.output_path) {
    html += `<div class="task-detail-row">
      <div class="task-detail-label">输出文件</div>
      <div class="task-detail-value">${t.output_path}</div>
    </div>`;
  }

  if (t.error) {
    html += `<div class="task-detail-row">
      <div class="task-detail-label">错误信息</div>
      <div class="task-detail-value task-error-text">${t.error}</div>
    </div>`;
  }

  // 操作按钮
  html += `<div class="task-detail-actions">`;
  if (t.status === "completed" && t.output_path) {
    const dlUrl = `/api/download?path=${encodeURIComponent(t.output_path)}`;
    html += `<a href="${dlUrl}" class="btn btn-accent" download>下载 docx</a>`;
  }
  html += `</div>`;

  detailContent.innerHTML = html;
  detailOverlay.classList.add("active");
  detailPanel.classList.add("active");
}

function closeDetail() {
  detailOverlay.classList.remove("active");
  detailPanel.classList.remove("active");
}

detailOverlay.addEventListener("click", closeDetail);

// ===================== Utils =====================

function formatTime(isoStr) {
  if (!isoStr) return "-";
  try {
    const d = new Date(isoStr);
    if (isNaN(d.getTime())) return isoStr;
    const yyyy = d.getFullYear();
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd} ${hh}:${mi}:${ss}`;
  } catch {
    return isoStr;
  }
}

// ===================== Auto Refresh =====================

function setupAutoRefresh() {
  if (refreshTimer) {
    clearInterval(refreshTimer);
    refreshTimer = null;
  }
  if (autoRefresh.checked) {
    refreshTimer = setInterval(loadTasks, 5000);
  }
}

// ===================== Event Bindings =====================

btnRefresh.addEventListener("click", loadTasks);
filterStatus.addEventListener("change", renderTasks);
filterSearch.addEventListener("input", renderTasks);
autoRefresh.addEventListener("change", setupAutoRefresh);

// ===================== Init =====================
loadTasks();
setupAutoRefresh();
