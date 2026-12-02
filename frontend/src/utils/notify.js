/**
 * Safely requests browser Notification permission without throwing on unsupported
 * mobile/PWA environments.
 */
export async function requestSafeNotificationPermission() {
  try {
    if (typeof window === 'undefined' || !('Notification' in window)) {
      return 'unsupported';
    }
    if (Notification.permission === 'granted') {
      return 'granted';
    }
    if (typeof Notification.requestPermission === 'function') {
      return await Notification.requestPermission();
    }
  } catch (err) {
    console.warn('Notification permission request failed:', err);
  }
  return 'denied';
}

/**
 * Displays a notification using ServiceWorkerRegistration.showNotification()
 * (required on Android Chrome PWAs), falling back safely to `new Notification()`
 * only when no Service Worker registration is available.
 */
export async function showSafeNotification(title, options = {}) {
  try {
    if (typeof window === 'undefined' || !('Notification' in window)) {
      return;
    }
    if (Notification.permission !== 'granted') {
      return;
    }

    if ('serviceWorker' in navigator && navigator.serviceWorker?.ready) {
      const registration = await navigator.serviceWorker.ready;
      if (registration && typeof registration.showNotification === 'function') {
        await registration.showNotification(title, options);
        return;
      }
    }

    // Fallback for environments without an active Service Worker registration
    try {
      new Notification(title, options);
    } catch {
      // Swallow Illegal constructor or unsupported environment errors
    }
  } catch (err) {
    console.warn('Safe notification failed:', err);
  }
}
