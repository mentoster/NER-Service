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
  const inputRaw = (input?.value || '').trim();
  const fallback = (config.apiBaseUrl || '').trim();
  const previous = getStoredValue('baseUrl');
  if (inputRaw !== previous) {
    setStoredValue('baseUrl', inputRaw);
  }
  const stored = getStoredValue('baseUrl');
  const resolved = inputRaw || stored || fallback;
  if (input && resolved && input.value !== resolved) {
    input.value = resolved;
  }
  return resolved;
}

function getAdminKey(input, config) {
  const inputRaw = (input?.value || '').trim();
  const fallback = (config.adminApiKey || '').trim();
  const previous = getStoredValue('adminKey');
  if (inputRaw !== previous) {
    setStoredValue('adminKey', inputRaw);
  }
  const stored = getStoredValue('adminKey');
  const resolved = inputRaw || stored || fallback;
  if (input && resolved && input.value !== resolved) {
    input.value = resolved;
  }
  return resolved;
}

const STORAGE_KEYS = {
  baseUrl: 'ner_docs_base_url',
  adminKey: 'ner_docs_admin_key',
};

function isStorageAvailable() {
  try {
    if (typeof window === 'undefined' || !('localStorage' in window)) {
      return false;
    }
    const testKey = '__ner_docs_storage_test__';
    window.localStorage.setItem(testKey, '1');
    window.localStorage.removeItem(testKey);
    return true;
  } catch (err) {
    return false;
  }
}

const STORAGE_ENABLED = isStorageAvailable();

function getStoredValue(name) {
  if (!STORAGE_ENABLED) {
    return null;
  }
  const key = STORAGE_KEYS[name] || name;
  const value = window.localStorage.getItem(key);
  return value !== null ? value : null;
}

function setStoredValue(name, value) {
  if (!STORAGE_ENABLED) {
    return;
  }
  const key = STORAGE_KEYS[name] || name;
  if (!value) {
    window.localStorage.removeItem(key);
  } else {
    window.localStorage.setItem(key, value);
  }
}

function initializePersistentInputs(config) {
  const nodes = document.querySelectorAll('[data-storage-key]');
  nodes.forEach((input) => {
    const storageName = input.dataset.storageKey;
    const stored = getStoredValue(storageName);
    const fallback = storageName === 'baseUrl'
      ? (config.apiBaseUrl || '')
      : storageName === 'adminKey'
        ? (config.adminApiKey || '')
        : '';

    if (stored !== null) {
      input.value = stored;
    } else if (!input.value && fallback) {
      input.value = fallback;
    }

    const persist = () => {
      const value = input.value.trim();
      setStoredValue(storageName, value);
    };

    input.addEventListener('change', persist);
    input.addEventListener('blur', persist);
    input.addEventListener('input', (event) => {
      if (event?.isComposing) {
        return;
      }
      persist();
    });
  });
}

function parsePrometheusText(text) {
  const metricsMap = new Map();
  const metaMap = new Map();
  const warnings = [];

  if (typeof text !== 'string') {
    return { metrics: [], warnings: ['Ответ метрик не является текстом.'] };
  }

  const helpTypeRegex = /^#\s*(HELP|TYPE)\s+([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(.*)$/;
  const sampleRegex = /^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)\s*(\d+)?$/;
  const labelRegex = /([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"/g;

  text.split(/\n/).forEach((rawLine) => {
    const line = rawLine.trim();
    if (!line) {
      return;
    }

    if (line.startsWith('#')) {
      const match = line.match(helpTypeRegex);
      if (!match) {
        return;
      }
      const [, directive, metricName, rest] = match;
      const meta = metaMap.get(metricName) || {};
      if (directive === 'HELP') {
        meta.help = rest?.trim() || '';
      } else if (directive === 'TYPE') {
        meta.type = rest?.trim() || '';
      }
      metaMap.set(metricName, meta);
      return;
    }

    const sampleMatch = line.match(sampleRegex);
    if (!sampleMatch) {
      warnings.push(`Не удалось разобрать строку: "${line}"`);
      return;
    }

    const [, metricName, labelPart, rawValue, rawTimestamp] = sampleMatch;
    const metric = metricsMap.get(metricName) || { name: metricName, samples: [] };

    const labels = {};
    if (labelPart) {
      let match;
      while ((match = labelRegex.exec(labelPart)) !== null) {
        const key = match[1];
        const value = match[2]
          .replace(/\\"/g, '"')
          .replace(/\\n/g, '\n')
          .replace(/\\r/g, '\r')
          .replace(/\\t/g, '\t')
          .replace(/\\\\/g, '\\');
        labels[key] = value;
      }
    }

    let value = Number(rawValue);
    if (!Number.isFinite(value)) {
      value = rawValue;
    }

    let timestamp;
    if (rawTimestamp) {
      const num = Number(rawTimestamp);
      if (Number.isFinite(num)) {
        const ms = num > 1e12 ? num : num * 1000;
        const date = new Date(ms);
        if (!Number.isNaN(date.getTime())) {
          timestamp = date.toISOString();
        } else {
          timestamp = rawTimestamp;
        }
      } else {
        timestamp = rawTimestamp;
      }
    }

    metric.samples.push({ labels, value, rawValue, timestamp });
    metricsMap.set(metricName, metric);
  });

  const metrics = Array.from(metricsMap.values()).map((metric) => {
    const meta = metaMap.get(metric.name) || {};
    return {
      ...metric,
      help: meta.help || '',
      type: meta.type || '',
    };
  }).sort((a, b) => a.name.localeCompare(b.name));

  return { metrics, warnings };
}

function formatMetricLabels(labels) {
  if (!labels || Object.keys(labels).length === 0) {
    return '—';
  }
  return Object.entries(labels)
    .map(([key, value]) => `${key}="${value}"`)
    .join(', ');
}

function renderMetrics(target, data, filterTerm = '') {
  if (!target) {
    return 0;
  }
  target.innerHTML = '';

  const term = filterTerm.trim().toLowerCase();
  const metrics = (data?.metrics || []).filter((metric) => {
    if (!term) return true;
    if (metric.name.toLowerCase().includes(term)) return true;
    return metric.samples.some((sample) =>
      Object.entries(sample.labels || {}).some(([key, value]) =>
        `${key}=${value}`.toLowerCase().includes(term)
      )
    );
  });

  if (metrics.length === 0) {
    const empty = document.createElement('p');
    empty.textContent = term ? 'Совпадений не найдено.' : 'Метрики не найдены.';
    target.appendChild(empty);
    return 0;
  }

  metrics.forEach((metric) => {
    const details = document.createElement('details');
    details.className = 'metric-block';
    details.open = metrics.length <= 8; // Открываем блоки, если их немного.

    const summary = document.createElement('summary');
    const count = metric.samples.length;
    summary.innerHTML = `<strong>${metric.name}</strong> <span class="badge">${metric.type || 'unknown'}</span> <span class="metric-count">${count} знач.</span>`;
    details.appendChild(summary);

    if (metric.help) {
      const help = document.createElement('p');
      help.className = 'metric-help';
      help.textContent = metric.help;
      details.appendChild(help);
    }

    const table = document.createElement('table');
    table.className = 'metrics-table';
    const thead = document.createElement('thead');
    thead.innerHTML = '<tr><th>Метки</th><th>Значение</th><th>Время (ISO)</th></tr>';
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    metric.samples.forEach((sample) => {
      const row = document.createElement('tr');

      const labelsCell = document.createElement('td');
      labelsCell.textContent = formatMetricLabels(sample.labels);
      row.appendChild(labelsCell);

      const valueCell = document.createElement('td');
      valueCell.textContent = sample.value;
      row.appendChild(valueCell);

      const tsCell = document.createElement('td');
      tsCell.textContent = sample.timestamp || '—';
      row.appendChild(tsCell);

      tbody.appendChild(row);
    });
    table.appendChild(tbody);

    details.appendChild(table);
    target.appendChild(details);
  });

  return metrics.length;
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
        if (baseInput) {
          baseInput.value = getBaseUrl(baseInput, config);
        }
        if (keyInput) {
          keyInput.value = getAdminKey(keyInput, config);
        }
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

function initMetricsViewerPage(config) {
  const baseInput = document.getElementById('metrics-base-url');
  const refreshBtn = document.getElementById('metrics-refresh-btn');
  const searchInput = document.getElementById('metrics-search');
  const output = document.getElementById('metrics-output');
  const stats = document.getElementById('metrics-stats');
  const warningsBox = document.getElementById('metrics-warnings');
  const rawPre = document.getElementById('metrics-raw');

  let lastData = null;
  let lastRawText = '';

  const updateWarnings = () => {
    if (!warningsBox) {
      return;
    }
    warningsBox.innerHTML = '';
    const warnings = lastData?.warnings || [];
    if (!warnings.length) {
      warningsBox.hidden = true;
      return;
    }
    const title = document.createElement('p');
    title.textContent = 'Предупреждения при разборе:';
    warningsBox.appendChild(title);

    const list = document.createElement('ul');
    warnings.forEach((warning) => {
      const li = document.createElement('li');
      li.textContent = warning;
      list.appendChild(li);
    });
    warningsBox.appendChild(list);
    warningsBox.hidden = false;
  };

  const updateStats = (renderedCount = 0) => {
    if (!stats) {
      return;
    }
    if (!lastData) {
      stats.textContent = 'Метрики ещё не загружены.';
      return;
    }
    const totalMetrics = lastData.metrics.length;
    const totalSamples = lastData.metrics.reduce((acc, metric) => acc + metric.samples.length, 0);
    const renderedSuffix = renderedCount && renderedCount !== totalMetrics
      ? ` (отфильтровано: ${renderedCount})`
      : '';
    stats.textContent = `Всего метрик: ${totalMetrics}, значений: ${totalSamples}${renderedSuffix}.`;
  };

  const updateRaw = () => {
    if (!rawPre) {
      return;
    }
    rawPre.textContent = lastRawText || 'Метрики ещё не загружены.';
  };

  const render = () => {
    const rendered = renderMetrics(output, lastData, searchInput?.value || '');
    updateStats(rendered);
    updateWarnings();
    updateRaw();
  };

  const loadMetrics = async () => {
    const baseUrl = getBaseUrl(baseInput, config);
    if (!baseUrl) {
      if (output) {
        output.innerHTML = '<p class="error">Укажите базовый URL сервиса.</p>';
      }
      lastData = null;
      lastRawText = '';
      updateStats();
      updateWarnings();
      updateRaw();
      return;
    }

    if (output) {
      output.innerHTML = '<p>Запрашиваем метрики...</p>';
    }
    updateStats();

    try {
      const url = combineUrl(baseUrl, config.endpoints.metrics);
      const response = await fetch(url);
      const raw = await response.text();
      if (!response.ok) {
        throw { status: response.status, payload: raw || response.statusText };
      }
      lastRawText = raw;
      lastData = parsePrometheusText(raw);
      render();
    } catch (err) {
      if (output) {
        output.innerHTML = '';
        const errorMsg = document.createElement('p');
        errorMsg.className = 'error';
        errorMsg.textContent = `Ошибка загрузки метрик: ${err.payload || err.status || err}`;
        output.appendChild(errorMsg);
      }
      lastData = null;
      lastRawText = '';
      updateStats();
      if (warningsBox) {
        warningsBox.hidden = true;
      }
      updateRaw();
    }
  };

  if (refreshBtn) {
    refreshBtn.addEventListener('click', loadMetrics);
  }
  if (searchInput) {
    searchInput.addEventListener('input', render);
  }

  // Автозапуск запроса при загрузке страницы.
  loadMetrics();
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
    initializePersistentInputs(config);
    const page = document.body.dataset.page;
    if (page === 'index') {
      initIndexPage(config);
    } else if (page === 'model-upload') {
      initModelUploadPage(config);
    } else if (page === 'backend-guide') {
      initBackendGuidePage(config);
    } else if (page === 'api-testing') {
      initApiTestingPage(config);
    } else if (page === 'metrics-viewer') {
      initMetricsViewerPage(config);
    }
  } catch (error) {
    displayConfigError(error);
  }
});
