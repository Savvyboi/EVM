const CACHE_NAME = 'stabilized-evm-v3';
const SHARE_CACHE_NAME = 'evm-share-target';
const APP_SHELL = ['./', './index.html', './manifest.webmanifest', './icon.svg'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => {}),
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key !== CACHE_NAME && key !== SHARE_CACHE_NAME)
          .map((key) => caches.delete(key)),
      ),
    ),
  );
  self.clients.claim();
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

  event.respondWith(
    caches.match(event.request).then(
      (cached) =>
        cached ||
        fetch(event.request)
          .then((response) => {
            if (response.ok && response.type === 'basic') {
              const copy = response.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
            }
            return response;
          })
          .catch(() => caches.match('./')),
    ),
  );
});
