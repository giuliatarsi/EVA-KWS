# EVA smartphone gateway

Flutter receives BLE `SOS`, obtains phone location, records the event in Firestore and requests contact push notifications through the Vercel/Firebase Cloud Messaging backend. Current app: `lib/main.dart`; the repository-root `code_app.dart` is historical.

## App setup

1. Install Flutter and run `flutter pub get` in this directory.
2. Configure your Firebase project for the target platform (`lib/firebase_options.dart` and platform service files). Enable email/password authentication, Firestore and Cloud Messaging; configure access rules for your deployment.
3. Set `vercelEndpoint` in `lib/main.dart` to your backend URL.
4. Run `flutter run` on a physical supported device and allow Bluetooth, location and notifications. Enable Bluetooth/location services and connect to `SOS_Bracelet_S3`.
5. Register user/contact accounts and configure emergency contacts. Recipients need the app, a registered FCM token and notification permission.

BLE service: `4fafc201-1fb5-459e-8fcc-c5c9c331914b`; characteristic: `beb5483e-36e1-4688-b7f5-ea07361b26a8`.

## Backend

In `eva-backend/`, run `npm ci` and deploy to Vercel. Set `FIREBASE_CREDENTIALS` in the deployment environment to the Firebase service-account JSON; do not commit private credentials. Endpoint: `/api/inviaNotifica`; JSON body: `mittente` (Firebase UID), `link_maps` (phone location link).

Firestore uses `utenti/{uid}`, its `contatti_emergenza` subcollection and `allarmi_emergenza`. Contact document IDs identify registered users; their user documents hold `fcmToken`.

The location is the phone's, not an independent bracelet GPS reading. Delivery depends on connectivity, permissions and app/platform behaviour; implementation alone does not establish background reliability or delivery latency.
