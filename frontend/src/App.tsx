import {
  AppstoreOutlined,
  ArrowRightOutlined,
  CheckOutlined,
  CloseOutlined,
  DeploymentUnitOutlined,
  MenuOutlined,
  MessageOutlined,
  PlusOutlined,
  SafetyCertificateOutlined,
  SettingOutlined,
  UserOutlined,
} from "@ant-design/icons";
import { App as AntApp, Modal } from "antd";
import { useEffect, useState } from "react";
import { ChatComposer } from "./components/ChatComposer";
import { ConversationThread } from "./components/ConversationThread";
import { Inspector } from "./components/Inspector";
import { useDeepAgentSession } from "./hooks/useDeepAgentSession";
import { API_BASE_URL } from "./lib/config";
const connectionLabels = {
  connected: "实时连接",
  connecting: "连接中",
  reconnecting: "正在重连",
  closed: "连接已关闭",
};
const failure = (error: unknown) =>
  error instanceof Error ? error.message : "操作失败，请稍后重试";
export default function App() {
  const session = useDeepAgentSession();
  const { message } = AntApp.useApp();
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState("activity");
  const [inspectorOpen, setInspectorOpen] = useState(
    () => window.innerWidth > 1040,
  );
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [projectOpen, setProjectOpen] = useState(false);
  const [projectDraft, setProjectDraft] = useState("");
  const projects = [
    ...new Set([
      "deepsearch",
      ...session.sessions.map((item) => item.projectId),
    ]),
  ];
  const current = session.session;
  const chats = session.sessions
    .filter((item) => item.projectId === current.projectId)
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  useEffect(() => {
    setQuery("");
    setSidebarOpen(false);
  }, [current.id]);
  useEffect(() => {
    if (current.status === "review") {
      setTab("activity");
      setInspectorOpen(true);
    }
  }, [current.status]);
  async function submit() {
    const value = query.trim();
    if (!value) return;
    setQuery("");
    try {
      await session.submitTask(value);
    } catch (error) {
      setQuery(value);
      void message.error(failure(error));
    }
  }
  function useExample(value: string) {
    setQuery(value);
    requestAnimationFrame(() =>
      document.getElementById("research-query")?.focus(),
    );
  }
  function selectProject(id: string) {
    const found = session.sessions.find((item) => item.projectId === id);
    if (found) session.selectSession(found.id);
    else session.newSession(id);
  }
  function createProject() {
    try {
      session.newSession(projectDraft.trim());
      setProjectOpen(false);
      setProjectDraft("");
    } catch (error) {
      void message.error(failure(error));
    }
  }
  return (
    <div
      className={`workspace-shell ${inspectorOpen ? "workspace-shell--inspector" : ""}`}
    >
      {sidebarOpen ? (
        <button
          className="mobile-scrim"
          aria-label="关闭侧边栏"
          onClick={() => setSidebarOpen(false)}
        />
      ) : null}
      <aside
        className={`sidebar ${sidebarOpen ? "sidebar--open" : ""}`}
        aria-label="项目与会话"
      >
        <a
          className="brand"
          href="#"
          onClick={(event) => event.preventDefault()}
        >
          <span className="brand-mark">
            <DeploymentUnitOutlined />
          </span>
          <span>
            DeepSearch<small>研究工作台</small>
          </span>
        </a>
        <button className="new-session" onClick={() => session.newSession()}>
          <PlusOutlined />
          <span>新建研究</span>
          <kbd>＋</kbd>
        </button>
        <div className="project-heading">
          <span>当前项目</span>
          <button
            className="icon-button"
            aria-label="新建项目"
            title="新建项目"
            onClick={() => setProjectOpen(true)}
          >
            <PlusOutlined />
          </button>
        </div>
        <div className="project-selector">
          <span className="project-avatar">
            <AppstoreOutlined />
          </span>
          <select
            aria-label="选择项目"
            value={current.projectId}
            onChange={(event) => selectProject(event.target.value)}
          >
            {projects.map((project) => (
              <option key={project} value={project}>
                {project === "deepsearch" ? "默认项目" : project}
              </option>
            ))}
          </select>
        </div>
        <div className="history-heading">
          <span>研究记录</span>
          <span>{chats.length}</span>
        </div>
        <nav className="session-list" aria-label="研究记录">
          {chats.map((chat) => (
            <button
              key={chat.id}
              className={`session-item ${chat.id === current.id ? "session-item--active" : ""}`}
              onClick={() => session.selectSession(chat.id)}
            >
              <MessageOutlined />
              <span>{chat.title}</span>
              {chat.status === "review" ? (
                <span className="session-review-dot" title="等待审查" />
              ) : chat.status === "running" ? (
                <span className="session-running-dot" title="执行中" />
              ) : null}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="workspace-note">
            <SafetyCertificateOutlined />
            <div>
              <strong>记忆随项目延续</strong>
              <p>研究、决策与下一步，保持衔接。</p>
            </div>
          </div>
          <button
            className="profile-button"
            onClick={() => setSettingsOpen(true)}
          >
            <span className="profile-avatar">
              <UserOutlined />
            </span>
            <span>
              <strong>本地工作区</strong>
              <small>DeepAgents · LangGraph</small>
            </span>
            <SettingOutlined />
          </button>
        </div>
      </aside>

      <main className="research-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button mobile-menu"
              aria-label="打开侧边栏"
              onClick={() => setSidebarOpen(true)}
            >
              <MenuOutlined />
            </button>
            <span className="breadcrumb-project">
              {current.projectId === "deepsearch"
                ? "默认项目"
                : current.projectId}
            </span>
            <span className="breadcrumb-slash">/</span>
            <strong title={current.title}>{current.title}</strong>
          </div>
          <div className="topbar-right">
            <span
              className={`connection-badge ${session.connectionState === "connected" ? "is-online" : ""}`}
            >
              <span />
              {connectionLabels[session.connectionState]}
            </span>
            <button
              className="panel-toggle"
              aria-label="切换工作区面板"
              onClick={() => setInspectorOpen((value) => !value)}
            >
              <AppstoreOutlined />
              <span>工作区</span>
              {current.status === "review" ? <i /> : null}
            </button>
          </div>
        </header>
        {session.error ? (
          <div className="error-banner" role="alert">
            <span>{session.error}</span>
            <button onClick={() => void session.refreshState()}>重试</button>
            <button
              className="icon-button"
              aria-label="关闭提示"
              onClick={session.dismissError}
            >
              <CloseOutlined />
            </button>
          </div>
        ) : null}
        <div className="research-scroll">
          <ConversationThread
            turns={current.turns}
            onUseExample={useExample}
            onOpenReview={() => {
              setTab("activity");
              setInspectorOpen(true);
            }}
          />
        </div>
        <ChatComposer
          query={query}
          setQuery={setQuery}
          status={current.status}
          connection={session.connectionState}
          uploading={session.isUploading}
          uploaded={current.uploaded}
          onUpload={(files) => {
            void session
              .uploadFiles(files)
              .then(() => message.success("附件已上传，可在本次会话中分析。"))
              .catch((error) => message.error(failure(error)));
          }}
          onSubmit={() => void submit()}
          onCancel={() => {
            void session
              .cancelCurrentTask()
              .catch((error) => message.error(failure(error)));
          }}
        />
      </main>

      {inspectorOpen ? (
        <button
          className="inspector-scrim"
          aria-label="关闭工作区面板"
          onClick={() => setInspectorOpen(false)}
        />
      ) : null}
      <div
        className={`inspector-shell ${inspectorOpen ? "inspector-shell--open" : ""}`}
      >
        <button
          className="inspector-mobile-close icon-button"
          aria-label="收起工作区面板"
          onClick={() => setInspectorOpen(false)}
        >
          <CloseOutlined />
        </button>
        <Inspector
          status={current.status}
          events={current.events}
          state={session.taskState}
          files={session.files}
          pending={session.pending}
          reviewToken={session.reviewToken}
          setReviewToken={session.setReviewToken}
          reviewError={session.reviewError}
          resuming={session.isResuming}
          onRefresh={() => void session.refreshState()}
          onRefreshFiles={() => {
            void session
              .refreshFiles()
              .catch((error) => message.error(failure(error)));
          }}
          onRefreshReview={() => void session.refreshReview()}
          onReview={(id, value) => {
            void session
              .submitReview(id, value)
              .then(() => message.success("审查已提交，任务继续执行。"))
              .catch((error) => message.error(failure(error)));
          }}
          tab={tab}
          setTab={setTab}
        />
      </div>

      <Modal
        title="工作区设置"
        open={settingsOpen}
        onCancel={() => setSettingsOpen(false)}
        footer={
          <button
            className="primary-button"
            onClick={() => setSettingsOpen(false)}
          >
            完成 <CheckOutlined />
          </button>
        }
      >
        <div className="settings-content">
          <label className="field-label">
            后端服务<code className="endpoint-value">{API_BASE_URL}</code>
          </label>
          <p className="panel-help">
            会话通过实时连接接收执行进度，审核操作使用独立口令。
          </p>
          <label className="field-label">
            审核口令
            <input
              type="password"
              autoComplete="off"
              value={session.reviewToken}
              onChange={(event) => session.setReviewToken(event.target.value)}
              placeholder="需要人工审查时填写"
            />
          </label>
          <p className="micro-copy">口令仅保存在当前页面内。</p>
          <div className="settings-session">
            <span>当前会话</span>
            <code>{current.id}</code>
          </div>
          <button
            className="text-button"
            onClick={() =>
              void navigator.clipboard
                .writeText(current.id)
                .then(() => message.success("会话标识已复制"))
                .catch(() => message.error("复制失败"))
            }
          >
            复制会话标识 <ArrowRightOutlined />
          </button>
        </div>
      </Modal>
      <Modal
        title="创建一个项目"
        open={projectOpen}
        onCancel={() => setProjectOpen(false)}
        footer={
          <button className="primary-button" onClick={createProject}>
            创建项目 <ArrowRightOutlined />
          </button>
        }
      >
        <div className="settings-content">
          <label className="field-label">
            项目标识
            <input
              value={projectDraft}
              onChange={(event) => setProjectDraft(event.target.value)}
              placeholder="例如 research-demo"
              onKeyDown={(event) => {
                if (event.key === "Enter") createProject();
              }}
            />
          </label>
          <p className="panel-help">
            使用英文、数字、下划线或连字符，最多 64
            位。会话和项目记忆按此标识归属。
          </p>
        </div>
      </Modal>
    </div>
  );
}
