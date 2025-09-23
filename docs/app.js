const configPromise = fetch('data.json', { cache: 'no-store' })
  .then((response) => {
    if (!response.ok) {
      throw new Error(`Не удалось загрузить data.json (статус ${response.status})`);
    }
    return response.json();
  });

function getByPath(obj, path) {
  return path.split('.').reduce((acc, key) => (acc && key in acc ? acc[key] : undefined), obj);
}

function combineUrl(base, path) {
  if (!base) return path;
  // Return path as-is if it's already an absolute URL
  if (/^https?:\/\//i.test(path)) return path;
  const sanitizedBase = base.replace(/\/?$/, '/');
  const sanitizedPath = path.replace(/^\//, '');
  return sanitizedBase + sanitizedPath;
}

function applyBindings(root, config) {
  root.querySelectorAll('[data-config]').forEach((el) => {
    const value = getByPath(config, el.dataset.config);
    if (value !== undefined) {
      el.textContent = value;
    }
  });

  root.querySelectorAll('[data-config-html]').forEach((el) => {
    const value = getByPath(config, el.dataset.configHtml);
    if (value !== undefined) {
      // Safely insert potentially-HTML content.
      // Only allow HTML when a trusted sanitizer (DOMPurify) is available.
      // Otherwise, fall back to textContent to avoid XSS.
      const safeValue = value === null || value === undefined ? '' : String(value);
      if (typeof window !== 'undefined' && window.DOMPurify) {
        try {
          el.innerHTML = window.DOMPurify.sanitize(safeValue);
        } catch (e) {
          // If sanitizer fails for any reason, fall back to textContent.
          el.textContent = safeValue;
        }
      } else {
        // No sanitizer available — treat value as plain text.
        el.textContent = safeValue;
      }
    }
  });

  root.querySelectorAll('[data-config-href]').forEach((el) => {
    const value = getByPath(config, el.dataset.configHref);
    if (value !== undefined) {
      el.setAttribute('href', value);
    }
  });

  root.querySelectorAll('[data-config-value]').forEach((el) => {
    const value = getByPath(config, el.dataset.configValue);
    if (value !== undefined) {
      el.value = value;
    }
  });

  root.querySelectorAll('[data-config-placeholder]').forEach((el) => {
    const value = getByPath(config, el.dataset.configPlaceholder);
    if (value !== undefined) {
      el.setAttribute('placeholder', value);
    }
  });
}

function setPreContent(target, data, { isError = false } = {}) {
  if (!target) return;
  const value = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  target.textContent = value;
  target.classList.toggle('error-output', isError);
}

async function performJsonRequest({ url, method = 'GET', headers = {}, body }) {
  const response = await fetch(url, { method, headers, body });
  const isJson = response.headers.get('content-type')?.includes('application/json');
  if (!response.ok) {
    const payload = isJson ? await response.json().catch(() => response.statusText) : await response.text();
    throw { status: response.status, payload };
  }
  return isJson ? response.json() : response.text();
}

function getBaseUrl(input, config) {
  const raw = (input?.value || config.apiBaseUrl || '').trim();
  return raw || config.apiBaseUrl || '';
}

function getAdminKey(input, config) {
  const raw = (input?.value || config.adminApiKey || '').trim();
  return raw;
}

function initIndexPage(config) {
  const healthBtn = document.getElementById('index-check-health');
  const baseInput = document.getElementById('index-base-url');
  const output = document.getElementById('index-health-output');

  if (healthBtn) {
    healthBtn.addEventListener('click', async () => {
      const baseUrl = getBaseUrl(baseInput, config);
      const url = combineUrl(baseUrl, config.endpoints.health);
      setPreContent(output, 'Выполняется запрос...', { isError: false });
      try {
        const data = await performJsonRequest({ url });
        setPreContent(output, data, { isError: false });
      } catch (err) {
        setPreContent(output, err.payload || err.status || err, { isError: true });
      }
    });
  }
}

function initModelUploadPage(config) {
  const baseInput = document.getElementById('upload-base-url');
  const keyInput = document.getElementById('upload-api-key');
  const uploadForm = document.getElementById('upload-form');
  const uploadOutput = document.getElementById('upload-output');
  const actionForm = document.getElementById('admin-actions-form');
  const actionOutput = document.getElementById('admin-actions-output');
  const modelIdInput = document.getElementById('admin-model-id');

  if (uploadForm) {
    uploadForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      const fileInput = document.getElementById('upload-file');
      const notesInput = document.getElementById('upload-notes');
      const baseUrl = getBaseUrl(baseInput, config);
      const adminKey = getAdminKey(keyInput, config);
      if (!fileInput?.files?.length) {
        setPreContent(uploadOutput, 'Выберите ZIP файл модели перед отправкой.', { isError: true });
        return;
      }
      if (!baseUrl) {
        setPreContent(uploadOutput, 'Укажите базовый URL сервиса.', { isError: true });
        return;
      }
      const formData = new FormData();
      formData.append('file', fileInput.files[0]);
      if (notesInput?.value) {
        formData.append('notes', notesInput.value);
      }
      setPreContent(uploadOutput, 'Загрузка выполняется...', { isError: false });
      try {
        const data = await performJsonRequest({
          url: combineUrl(baseUrl, config.endpoints.adminUpload),
          method: 'POST',
          headers: { 'X-API-Key': adminKey },
          body: formData
        });
        setPreContent(uploadOutput, data, { isError: false });
        uploadForm.reset();
        applyBindings(uploadForm, config);
      } catch (err) {
        setPreContent(uploadOutput, err.payload || err.status || err, { isError: true });
      }
    });
  }

  if (actionForm) {
    actionForm.querySelectorAll('button[data-action]').forEach((btn) => {
      btn.addEventListener('click', async (event) => {
        event.preventDefault();
        const action = btn.dataset.action;
        const baseUrl = getBaseUrl(baseInput, config);
        const adminKey = getAdminKey(keyInput, config);
        const modelId = modelIdInput?.value?.trim();
        if (!baseUrl) {
          setPreContent(actionOutput, 'Укажите базовый URL сервиса.', { isError: true });
          return;
        }
        try {
          let url;
          if (action === 'list') {
            url = combineUrl(baseUrl, config.endpoints.adminList);
          } else {
            if (!modelId) {
              setPreContent(actionOutput, 'Укажите идентификатор модели.', { isError: true });
              return;
            }
            const replacements = { model_id: modelId };
            if (action === 'activate') {
              url = combineUrl(baseUrl, config.endpoints.adminActivate.replace('{model_id}', encodeURIComponent(modelId)));
            } else if (action === 'status') {
              url = combineUrl(baseUrl, config.endpoints.adminStatus.replace('{model_id}', encodeURIComponent(modelId)));
            }
          }
          if (!url) {
            setPreContent(actionOutput, 'Неизвестное действие.', { isError: true });
            return;
          }
          setPreContent(actionOutput, 'Запрос выполняется...', { isError: false });
          const method = action === 'list' || action === 'status' ? 'GET' : 'POST';
          const data = await performJsonRequest({
            url,
            method,
            headers: { 'X-API-Key': adminKey }
          });
          setPreContent(actionOutput, data, { isError: false });
        } catch (err) {
          setPreContent(actionOutput, err.payload || err.status || err, { isError: true });
        }
      });
    });
  }
}

function initBackendGuidePage(config) {
  const baseInput = document.getElementById('backend-base-url');
  const healthBtn = document.getElementById('backend-health-btn');
  const metricsBtn = document.getElementById('backend-metrics-btn');
  const output = document.getElementById('backend-output');

  const runRequest = async (path, parser = 'json') => {
    const baseUrl = getBaseUrl(baseInput, config);
    if (!baseUrl) {
      setPreContent(output, 'Укажите базовый URL сервиса.', { isError: true });
      return;
    }
    const url = combineUrl(baseUrl, path);
    setPreContent(output, 'Запрос выполняется...', { isError: false });
    try {
      let data;
      if (parser === 'json') {
        data = await performJsonRequest({ url });
      } else {
        const response = await fetch(url);
        if (!response.ok) {
          throw { status: response.status, payload: await response.text() };
        }
        data = (await response.text()).split('\n').slice(0, 50).join('\n');
      }
      setPreContent(output, data, { isError: false });
    } catch (err) {
      setPreContent(output, err.payload || err.status || err, { isError: true });
    }
  };

  if (healthBtn) {
    healthBtn.addEventListener('click', () => runRequest(config.endpoints.health));
  }
  if (metricsBtn) {
    metricsBtn.addEventListener('click', () => runRequest(config.endpoints.metrics, 'text'));
  }
}

function initApiTestingPage(config) {
  const baseInput = document.getElementById('testing-base-url');
  const keyInput = document.getElementById('testing-api-key');
  const textInput = document.getElementById('testing-text');
  const predictBtn = document.getElementById('testing-predict-btn');
  const healthBtn = document.getElementById('testing-health-btn');
  const listBtn = document.getElementById('testing-admin-list-btn');
  const output = document.getElementById('testing-output');

  if (textInput && !textInput.value && config.samplePredictText) {
    textInput.value = config.samplePredictText;
  }

  if (predictBtn) {
    predictBtn.addEventListener('click', async () => {
      const baseUrl = getBaseUrl(baseInput, config);
      const text = textInput?.value?.trim();
      if (!baseUrl) {
        setPreContent(output, 'Укажите базовый URL сервиса.', { isError: true });
        return;
      }
      if (!text) {
        setPreContent(output, 'Введите текст для распознавания.', { isError: true });
        return;
      }
      setPreContent(output, 'Отправка запроса...', { isError: false });
      try {
        const data = await performJsonRequest({
          url: combineUrl(baseUrl, config.endpoints.predict),
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input: text })
        });
        setPreContent(output, data, { isError: false });
      } catch (err) {
        setPreContent(output, err.payload || err.status || err, { isError: true });
      }
    });
  }

  if (healthBtn) {
    healthBtn.addEventListener('click', async () => {
      const baseUrl = getBaseUrl(baseInput, config);
      if (!baseUrl) {
        setPreContent(output, 'Укажите базовый URL сервиса.', { isError: true });
        return;
      }
      setPreContent(output, 'Проверяем готовность...', { isError: false });
      try {
        const data = await performJsonRequest({ url: combineUrl(baseUrl, config.endpoints.health) });
        setPreContent(output, data, { isError: false });
      } catch (err) {
        setPreContent(output, err.payload || err.status || err, { isError: true });
      }
    });
  }

  if (listBtn) {
    listBtn.addEventListener('click', async () => {
      const baseUrl = getBaseUrl(baseInput, config);
      const adminKey = getAdminKey(keyInput, config);
      if (!baseUrl) {
        setPreContent(output, 'Укажите базовый URL сервиса.', { isError: true });
        return;
      }
      setPreContent(output, 'Запрашиваем список моделей...', { isError: false });
      try {
        const data = await performJsonRequest({
          url: combineUrl(baseUrl, config.endpoints.adminList),
          headers: { 'X-API-Key': adminKey }
        });
        setPreContent(output, data, { isError: false });
      } catch (err) {
        setPreContent(output, err.payload || err.status || err, { isError: true });
      }
    });
  }
}

function displayConfigError(error) {
  const container = document.querySelector('[data-role="config-error"]');
  if (container) {
    container.textContent = `Ошибка загрузки конфигурации: ${error.message || error}`;
    container.hidden = false;
  } else {
    console.error(error);
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  try {
    const config = await configPromise;
    window.docConfig = config;
    document.title = `${config.projectName || 'Сервис NER'} — ${document.title}`;
    applyBindings(document, config);
    const page = document.body.dataset.page;
    if (page === 'index') {
      initIndexPage(config);
    } else if (page === 'model-upload') {
      initModelUploadPage(config);
    } else if (page === 'backend-guide') {
      initBackendGuidePage(config);
    } else if (page === 'api-testing') {
      initApiTestingPage(config);
    }
  } catch (error) {
    displayConfigError(error);
  }
});
