#include <WiFi.h>
#include <esp_wifi.h>

// =================================
// NEXUS WIFI MANAGER
// =================================

const char* WIFI_SSID = "TEN_WIFI";
const char* WIFI_PASSWORD = "MAT_KHAU_WIFI";

const char* AP_SSID = "NEXUS_SETUP";
const char* AP_PASSWORD = "12345678";

unsigned long lastCheck = 0;
unsigned long lastReconnect = 0;

const unsigned long CHECK_INTERVAL = 5000;
const unsigned long RECONNECT_INTERVAL = 10000;

bool apStarted = false;

// =================================
// WIFI CONNECTION
// =================================

void connectWiFi() {
  Serial.println("\nConnecting to WiFi...");

  WiFi.mode(WIFI_AP_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

// =================================
// ACCESS POINT
// =================================

void startAccessPoint() {
  Serial.println("Starting NEXUS Access Point...");

  bool result = WiFi.softAP(
    AP_SSID,
    AP_PASSWORD,
    6,      // Channel
    false,  // Visible SSID
    4       // Maximum clients
  );

  if (result) {
    apStarted = true;

    Serial.print("AP IP: ");
    Serial.println(WiFi.softAPIP());

    // Requested TX power: 78 * 0.25 = 19.5 dBm
    esp_err_t resultPower = esp_wifi_set_max_tx_power(78);
    if (resultPower != ESP_OK) {
      Serial.printf("Could not set TX power (error %d)\\n", resultPower);
    }
  } else {
    Serial.println("Could not start Access Point.");
  }
}

// =================================
// SIGNAL INFORMATION
// =================================

void showWiFiInfo() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi: DISCONNECTED");
    return;
  }

  Serial.println("\\n===== WIFI INFORMATION =====");

  Serial.print("SSID: ");
  Serial.println(WiFi.SSID());

  Serial.print("IP: ");
  Serial.println(WiFi.localIP());

  Serial.print("Gateway: ");
  Serial.println(WiFi.gatewayIP());

  Serial.print("RSSI: ");
  Serial.print(WiFi.RSSI());
  Serial.println(" dBm");

  Serial.print("Channel: ");
  Serial.println(WiFi.channel());

  Serial.print("MAC: ");
  Serial.println(WiFi.macAddress());

  Serial.println("============================");
}

// =================================
// WIFI SCANNER
// =================================

void scanWiFi() {
  Serial.println("\\nScanning WiFi...");

  int count = WiFi.scanNetworks();

  if (count < 0) {
    Serial.printf("WiFi scan failed: %d\\n", count);
    return;
  }

  for (int i = 0; i < count; i++) {
    Serial.print(i + 1);
    Serial.print(". ");

    Serial.print(WiFi.SSID(i));

    Serial.print(" | RSSI: ");
    Serial.print(WiFi.RSSI(i));

    Serial.print(" dBm | Channel: ");
    Serial.print(WiFi.channel(i));

    Serial.println();
  }

  WiFi.scanDelete();
}

// =================================
// RECONNECTION
// =================================

void reconnectWiFi() {
  if (WiFi.status() == WL_CONNECTED) {
    return;
  }

  if (millis() - lastReconnect >= RECONNECT_INTERVAL) {
    lastReconnect = millis();

    Serial.println("Reconnecting...");
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

// =================================
// SETUP
// =================================

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("================================");
  Serial.println("       NEXUS WIFI MANAGER       ");
  Serial.println("================================");

  connectWiFi();
  startAccessPoint();

  Serial.println("NEXUS initialized!");
}

// =================================
// MAIN LOOP
// =================================

void loop() {
  reconnectWiFi();

  if (millis() - lastCheck >= CHECK_INTERVAL) {
    lastCheck = millis();
    showWiFiInfo();
  }

  // Serial Monitor commands (115200 baud)
  if (Serial.available()) {
    char command = Serial.read();

    switch (command) {
      case 's':
      case 'S':
        scanWiFi();
        break;

      case 'i':
      case 'I':
        showWiFiInfo();
        break;

      case 'r':
      case 'R':
        Serial.println("Manual reconnect requested.");
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        break;

      default:
        break;
    }
  }
}
