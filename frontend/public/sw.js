const CACHE_NAME = 'stabilized-evm-v4';
const SHARE_CACHE_NAME = 'evm-share-target';
const APP_SHELL = ['./', './manifest.webmanifest', './icon.svg'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then(async (cache) => {
        await Promise.all(
          APP_SHELL.map(async (url) => {
            try {
              const res = await fetch(url, { cache: 'no-cache' });
              if (res.ok) {
                await cache.put(url, res);
              }
            } catch {
              // Ignore offline pre-cache miss during install
            }
          }),
        );
      })
      .catch(() => {}),
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      const staleKeys = keys.filter((key) => key !== CACHE_NAME && key !== SHARE_CACHE_NAME);
      await Promise.all(staleKeys.map((key) => caches.delete(key)));
      await self.clients.claim();
      if (staleKeys.length > 0) {
        const windowClients = await self.clients.matchAll({
          type: 'window',
          includeUncontrolled: true,
        });
        await Promise.all(
          windowClients.map((client) =>
            typeof client.navigate === 'function'
              ? client.navigate(client.url).catch(() => null)
              : Promise.resolve(null),
          ),
        );
      }
    })(),
  );
});

self.addEventListener('fetch', (event) => {
  const reqUrl = new URL(event.request.url);
  if (event.request.method === 'POST' && reqUrl.searchParams.get('share-target') === '1') {
    event.respondWith(
      (async () => {
        try {
          const formData = await event.request.formData();
          const file = formData.get('video');
          if (file && typeof file !== 'string') {
            const cache = await caches.open(SHARE_CACHE_NAME);
            const headers = new Headers({
              'Content-Type': file.type || 'video/mp4',
              'X-File-Name': encodeURIComponent(file.name || 'shared-video.mp4'),
            });
            await cache.put('./shared-video', new Response(file, { headers }));
          }
        } catch {
          // Ignore malformed share payload and still redirect cleanly
        }
        return Response.redirect('./?shared-video=1', 303);
      })(),
    );
    return;
  }

  if (event.request.method !== 'GET') return;
  if (reqUrl.origin !== self.location.origin) return;

  const isNavigation =
    event.request.mode === 'navigate' ||
    (event.request.headers.get('accept') || '').includes('text/html');

  // HTML navigations must be Network-First so new deploys never load stale asset hashes
  if (isNavigation) {
    event.respondWith(
      fetch(event.request, { cache: 'no-cache' })
        .then((response) => {
          if (response.ok) {
            const copyForReq = response.clone();
            const copyForRoot = response.clone();
            caches.open(CACHE_NAME).then((cache) => {
              cache.put(event.request, copyForReq).catch(() => {});
              cache.put('./', copyForRoot).catch(() => {});
            });
          }
          return response;
        })
        .catch(async () => {
          const cached = (await caches.match(event.request)) || (await caches.match('./'));
          return cached || Response.error();
        }),
    );
    return;
  }

  // Immutable hashed bundles in /assets/: Cache-First (never fall back to HTML!)
  if (reqUrl.pathname.includes('/assets/')) {
    event.respondWith(
      caches.match(event.request).then(async (cached) => {
        if (cached && !(cached.headers.get('content-type') || '').includes('text/html')) {
          return cached;
        }
        const response = await fetch(event.request);
        const ct = response.headers.get('content-type') || '';
        if (response.ok && response.type === 'basic' && !ct.includes('text/html')) {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy).catch(() => {}));
        }
        return response;
      }),
    );
    return;
  }

  // Other same-origin static assets: Network-First with cache fallback
  event.respondWith(
    fetch(event.request)
      .then((response) => {
        if (response.ok && response.type === 'basic') {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy).catch(() => {}));
        }
        return response;
      })
      .catch(async () => {
        const cached = await caches.match(event.request);
        return cached || Response.error();
      }),
  );
});
