'use strict';
const repoURL = 'https://github.com/GitHubSummoner/looptf-survey';
const apiURL = 'https://api.github.com/repos/GitHubSummoner/looptf-survey/issues?state=all&sort=updated&direction=desc&per_page=100';
const list = document.querySelector('#issue-list');
const statusLine = document.querySelector('#sync-status');
const fallback = document.querySelector('#fallback');
const refresh = document.querySelector('#refresh');

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function issueCard(issue) {
  const card = element('article', undefined, 'card');
  card.append(element('span', `#${issue.number} · ${issue.state === 'closed' ? '已关闭' : '开放中'}`, 'state'));
  const heading = element('h3');
  const title = element('a', issue.title);
  // Construct links from a validated number; never inject API HTML or arbitrary URLs.
  title.href = `${repoURL}/issues/${issue.number}`;
  heading.append(title);
  card.append(heading);
  const labels = element('div', undefined, 'labels');
  issue.labels.forEach(label => labels.append(element('span', label.name, 'label')));
  if (!issue.labels.length) labels.append(element('span', '无标签', 'label'));
  card.append(labels);
  const updated = new Date(issue.updated_at);
  card.append(element('p', `最近更新：${updated.toLocaleString('zh-CN')} · ${issue.comments} 条评论`));
  const progress = element('a', '查看进度、评论与报告链接 →');
  progress.href = `${title.href}#issuecomment-new`;
  card.append(progress);
  return card;
}

async function loadIssues() {
  refresh.disabled = true;
  list.replaceChildren();
  fallback.hidden = false;
  statusLine.textContent = '正在读取 GitHub 公开 API；以下静态入口仍可使用。';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch(apiURL, {
      headers: { Accept: 'application/vnd.github+json' },
      credentials: 'omit',
      cache: 'no-store',
      signal: controller.signal
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (!Array.isArray(data)) throw new Error('响应格式异常');
    const issues = data.filter(item => !item.pull_request);
    const fragment = document.createDocumentFragment();
    for (const issue of issues) {
      if (!Number.isSafeInteger(issue.number) || issue.number <= 0 ||
          typeof issue.title !== 'string' || !Array.isArray(issue.labels) ||
          !issue.labels.every(label => label && typeof label.name === 'string') ||
          !['open', 'closed'].includes(issue.state) ||
          !Number.isFinite(Date.parse(issue.updated_at)) ||
          !Number.isSafeInteger(issue.comments)) throw new Error('响应格式异常');
      fragment.append(issueCard(issue));
    }
    list.replaceChildren(fragment);
    fallback.hidden = true;
    statusLine.textContent = `读取成功 · ${new Date().toLocaleString('zh-CN')}（本地时间）· 本次显示 ${issues.length} 个 Issue${data.length === 100 ? '，已达读取上限，请到 GitHub 查看全部' : ''}。${issues.length ? '标签为此次读取结果。' : '此次未返回 Issue。'}`;
  } catch (error) {
    list.replaceChildren();
    fallback.hidden = false;
    const reason = error.name === 'AbortError' ? '请求超时' :
      /^HTTP \d{3}$/.test(error.message) ? error.message : '网络不可用或响应异常';
    statusLine.textContent = `实时状态读取失败（${reason}）。当前为静态备用导航，未显示实时标签；请到 GitHub 查看最新进度，或点击刷新重试。`;
  } finally {
    clearTimeout(timeout);
    refresh.disabled = false;
  }
}
refresh.hidden = false;
refresh.addEventListener('click', loadIssues);
loadIssues();
