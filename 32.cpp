#if defined(__has_include)
#if __has_include(<Arduino.h>) && \
    __has_include(<BLEDevice.h>) && \
    __has_include(<BLEUtils.h>) && \
    __has_include(<BLEScan.h>) && \
    __has_include(<BLEAdvertisedDevice.h>) && \
    __has_include(<BLEClient.h>) && \
    __has_include(<BLERemoteService.h>) && \
    __has_include(<BLERemoteCharacteristic.h>)
#define ESP32_BLE_TOOLCHAIN_AVAILABLE 1
#else
#define ESP32_BLE_TOOLCHAIN_AVAILABLE 0
#endif
#else
#define ESP32_BLE_TOOLCHAIN_AVAILABLE 0
#endif

#if ESP32_BLE_TOOLCHAIN_AVAILABLE
#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <BLEClient.h>
#include <BLERemoteService.h>
#include <BLERemoteCharacteristic.h>
#include <vector>
#include <algorithm>
#include <cstring>
#include <string>
#include <map>

// ============================================================================
// CẤU HÌNH HỆ THỐNG
// ============================================================================
static const int SCAN_SECONDS = 4;
static const size_t MAX_CONNECTIONS = 5;          // Điều chỉnh tùy theo RAM thực tế
static const unsigned long SCAN_INTERVAL_MS = 2500;
static const unsigned long COOLDOWN_MS = 10000;   // Thời gian chờ trước khi thử lại thiết bị lỗi

enum class FilterMode {
    ALL_CONNECTABLE,
    NAME_CONTAINS,
    RSSI_ABOVE
};

struct CandidateDevice {
    std::string addressStr;
    std::string name;
    int rssi;
    bool connectable;
    BLEAdvertisedDevice* rawDevice;
};

struct RetryEntry {
    std::string addressStr;
    unsigned long blockedUntilMs;
};

struct PeerSession {
    std::string addressStr;
    std::string name;
    int lastRssi;
    unsigned long connectedAtMs;
    BLEClient* client;
    std::vector<BLERemoteCharacteristic*> writableChars;
};

static FilterMode gFilterMode = FilterMode::ALL_CONNECTABLE;
static std::string gNameFilter = "";
static int gMinRssi = -85;

static BLEScan* gScan = nullptr;
static std::vector<CandidateDevice> gCandidates;
static std::vector<RetryEntry> gCooldownList;
static std::vector<PeerSession> gPeers;

// ============================================================================
// HÀM TIỆN ÍCH BỘ NHỚ & BỘ LỌC
// ============================================================================
void clearCandidates() {
    for (auto& c : gCandidates) {
        delete c.rawDevice;
        c.rawDevice = nullptr;
    }
    gCandidates.clear();
}

bool isCoolingDown(const std::string& addr, unsigned long nowMs) {
    for (size_t i = 0; i < gCooldownList.size(); ) {
        if (nowMs >= gCooldownList[i].blockedUntilMs) {
            gCooldownList.erase(gCooldownList.begin() + i);
        } else if (gCooldownList[i].addressStr == addr) {
            return true;
        } else {
            ++i;
        }
    }
    return false;
}

void addCooldown(const std::string& addr, unsigned long nowMs) {
    for (auto& entry : gCooldownList) {
        if (entry.addressStr == addr) {
            entry.blockedUntilMs = nowMs + COOLDOWN_MS;
            return;
        }
    }
    gCooldownList.push_back({addr, nowMs + COOLDOWN_MS});
}

bool isAlreadyConnected(const std::string& addr) {
    for (const auto& p : gPeers) {
        if (p.addressStr == addr && p.client && p.client->isConnected()) {
            return true;
        }
    }
    return false;
}

bool passesFilter(const std::string& name, int rssi) {
    switch (gFilterMode) {
        case FilterMode::ALL_CONNECTABLE:
            return true;
        case FilterMode::NAME_CONTAINS:
            if (gNameFilter.empty()) return true;
            return name.find(gNameFilter) != std::string::npos;
        case FilterMode::RSSI_ABOVE:
            return rssi >= gMinRssi;
    }
    return true;
}

// ============================================================================
// CALLBACK QUÉT THIẾT BỊ BLE
// ============================================================================
class SmartScanCallbacks : public BLEAdvertisedDeviceCallbacks {
    void onResult(BLEAdvertisedDevice advertisedDevice) override {
        if (!advertisedDevice.isConnectable()) {
            return;
        }

        std::string addr = advertisedDevice.getAddress().toString();
        std::string devName = advertisedDevice.haveName() ? advertisedDevice.getName() : "(no name)";
        int rssi = advertisedDevice.getRSSI();

        if (!passesFilter(devName, rssi)) {
            return;
        }

        unsigned long now = millis();
        if (isAlreadyConnected(addr) || isCoolingDown(addr, now)) {
            return;
        }

        for (auto& c : gCandidates) {
            if (c.addressStr == addr) {
                if (rssi > c.rssi) {
                    c.rssi = rssi;
                }
                if (c.name == "(no name)" && devName != "(no name)") {
                    c.name = devName;
                }
                return;
            }
        }

        CandidateDevice item;
        item.addressStr = addr;
        item.name = devName;
        item.rssi = rssi;
        item.connectable = true;
        item.rawDevice = new BLEAdvertisedDevice(advertisedDevice);
        gCandidates.push_back(item);
    }
};

static SmartScanCallbacks gScanCallbacks;

// ============================================================================
// KHÁM PHÁ GATT & ĐĂNG KÝ NOTIFY
// ============================================================================
static void genericNotifyCallback(BLERemoteCharacteristic* pChar,
                                  uint8_t* pData,
                                  size_t length,
                                  bool isNotify) {
    Serial.printf("\n[RX %s] Char UUID: %s | Len: %u | Hex: ",
                  isNotify ? "NOTIFY" : "INDICATE",
                  pChar->getUUID().toString().c_str(),
                  (unsigned)length);
    for (size_t i = 0; i < length; ++i) {
        Serial.printf("%02X ", pData[i]);
    }
    Serial.println();
}

void inspectAndSubscribeGatt(PeerSession& session) {
    BLEClient* client = session.client;
    if (!client || !client->isConnected()) return;

    std::map<std::string, BLERemoteService*>* services = client->getServices();
    if (!services || services->empty()) {
        Serial.println("  -> Khong tim thay GATT Service nao.");
        return;
    }

    session.writableChars.clear();
    Serial.printf("  -> Tim thay %u Service:\n", (unsigned)services->size());

    for (auto& kv : *services) {
        BLERemoteService* svc = kv.second;
        if (!svc) continue;
        Serial.printf("     [Service] %s\n", svc->getUUID().toString().c_str());

        std::map<std::string, BLERemoteCharacteristic*>* chars = svc->getCharacteristics();
        if (!chars) continue;

        for (auto& ckv : *chars) {
            BLERemoteCharacteristic* ch = ckv.second;
            if (!ch) continue;

            Serial.printf("       - [Char] %s | R:%d W:%d WNR:%d N:%d I:%d\n",
                          ch->getUUID().toString().c_str(),
                          ch->canRead(),
                          ch->canWrite(),
                          ch->canWriteNoResponse(),
                          ch->canNotify(),
                          ch->canIndicate());

            if (ch->canWrite() || ch->canWriteNoResponse()) {
                session.writableChars.push_back(ch);
            }

            if (ch->canNotify() || ch->canIndicate()) {
                if (ch->canNotify()) {
                    ch->registerForNotify(genericNotifyCallback, true);
                }
                if (ch->canIndicate()) {
                    ch->registerForNotify(genericNotifyCallback, false);
                }
            }
        }
    }
}

// ============================================================================
// KẾT NỐI & DỌN DẸP PHIÊN
// ============================================================================
void cleanupDisconnectedPeers() {
    unsigned long now = millis();
    for (size_t i = 0; i < gPeers.size(); ) {
        PeerSession& p = gPeers[i];
        bool alive = (p.client != nullptr) && p.client->isConnected();
        if (!alive) {
            Serial.printf("[DISCONNECTED] #%u %s (%s)\n",
                          (unsigned)i, p.name.c_str(), p.addressStr.c_str());
            if (p.client) {
                delete p.client;
                p.client = nullptr;
            }
            addCooldown(p.addressStr, now);
            gPeers.erase(gPeers.begin() + i);
        } else {
            ++i;
        }
    }
}

void connectRankedCandidates() {
    if (gCandidates.empty()) return;

    std::sort(gCandidates.begin(), gCandidates.end(),
              [](const CandidateDevice& a, const CandidateDevice& b) {
                  return a.rssi > b.rssi;
              });

    unsigned long now = millis();
    for (auto& cand : gCandidates) {
        if (gPeers.size() >= MAX_CONNECTIONS) break;
        if (!cand.rawDevice || isAlreadyConnected(cand.addressStr) || isCoolingDown(cand.addressStr, now)) {
            continue;
        }

        Serial.printf("[CONNECTING] %s (%s, RSSI: %d)...\n",
                      cand.name.c_str(), cand.addressStr.c_str(), cand.rssi);

        BLEClient* client = BLEDevice::createClient();
        client->setClientCallbacks(nullptr);

        if (client->connect(cand.rawDevice)) {
            PeerSession session;
            session.addressStr = cand.addressStr;
            session.name = cand.name;
            session.lastRssi = cand.rssi;
            session.connectedAtMs = millis();
            session.client = client;

            Serial.printf("[CONNECTED] Slot #%u -> %s (%s)\n",
                          (unsigned)gPeers.size(), session.name.c_str(), session.addressStr.c_str());
            inspectAndSubscribeGatt(session);
            gPeers.push_back(session);
        } else {
            Serial.printf("[FAILED] %s (%s) -> Tam ngung %lus\n",
                          cand.name.c_str(), cand.addressStr.c_str(), COOLDOWN_MS / 1000);
            delete client;
            addCooldown(cand.addressStr, millis());
        }
    }

    clearCandidates();
}

void runScanCycle() {
    if (!gScan || gPeers.size() >= MAX_CONNECTIONS) return;

    clearCandidates();
    Serial.printf("\n[SCAN] Quet BLE (%ds) | Dang ket noi: %u/%u\n",
                  SCAN_SECONDS, (unsigned)gPeers.size(), (unsigned)MAX_CONNECTIONS);

    gScan->start(SCAN_SECONDS, false);
    Serial.printf("[SCAN] Tim thay %u ung vien phu hop.\n", (unsigned)gCandidates.size());

    connectRankedCandidates();
    gScan->clearResults();
}

// ============================================================================
// ĐIỀU KHIỂN QUA SERIAL MONITOR
// ============================================================================
void printConnectedList() {
    Serial.println("\n=== DANH SACH THIET BI DANG KET NOI ===");
    if (gPeers.empty()) {
        Serial.println("(Chua co thiet bi nao)");
        return;
    }
    for (size_t i = 0; i < gPeers.size(); ++i) {
        const auto& p = gPeers[i];
        bool alive = p.client && p.client->isConnected();
        Serial.printf("[%u] %s | MAC: %s | RSSI: %d | Alive: %s | WritableChars: %u\n",
                      (unsigned)i, p.name.c_str(), p.addressStr.c_str(),
                      p.lastRssi, alive ? "YES" : "NO", (unsigned)p.writableChars.size());
    }
}

void disconnectSlot(size_t idx) {
    if (idx >= gPeers.size()) {
        Serial.println("[ERR] Slot khong hop le.");
        return;
    }
    PeerSession& p = gPeers[idx];
    if (p.client) {
        if (p.client->isConnected()) {
            p.client->disconnect();
        }
        delete p.client;
        p.client = nullptr;
    }
    addCooldown(p.addressStr, millis());
    Serial.printf("[INFO] Da ngat ket noi slot #%u (%s)\n", (unsigned)idx, p.addressStr.c_str());
    gPeers.erase(gPeers.begin() + idx);
}

void handleSerialCommands() {
    if (!Serial.available()) return;
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.isEmpty()) return;

    if (line.equalsIgnoreCase("list")) {
        printConnectedList();
    } else if (line.equalsIgnoreCase("scan")) {
        runScanCycle();
    } else if (line.startsWith("disconnect ")) {
        String arg = line.substring(11);
        arg.trim();
        if (arg.length() > 0 && isDigit(arg.charAt(0))) {
            disconnectSlot((size_t)arg.toInt());
        } else {
            Serial.println("[ERR] Cu phap: disconnect <slot>");
        }
    } else if (line.startsWith("rssi ")) {
        gMinRssi = line.substring(5).toInt();
        gFilterMode = FilterMode::RSSI_ABOVE;
        Serial.printf("[FILTER] RSSI >= %d dBm\n", gMinRssi);
    } else if (line.startsWith("name ")) {
        String val = line.substring(5);
        val.trim();
        gNameFilter = val.c_str();
        gFilterMode = FilterMode::NAME_CONTAINS;
        Serial.printf("[FILTER] Ten chua: '%s'\n", gNameFilter.c_str());
    } else if (line.equalsIgnoreCase("all")) {
        gFilterMode = FilterMode::ALL_CONNECTABLE;
        Serial.println("[FILTER] Tat ca thiet bi BLE connectable");
    } else {
        Serial.println("Lenh ho tro: list | scan | disconnect <slot> | rssi <dbm> | name <chuoi> | all");
    }
}

// ============================================================================
// SETUP & LOOP
// ============================================================================
void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("\n=== ESP32-S3 BLE MULTI-CLIENT PRO ===");

    BLEDevice::init("ESP32_S3_Pro_Hub");
    gScan = BLEDevice::getScan();
    gScan->setAdvertisedDeviceCallbacks(&gScanCallbacks, false);
    gScan->setActiveScan(true);
    gScan->setInterval(100);
    gScan->setWindow(80);

    runScanCycle();
}

void loop() {
    handleSerialCommands();
    cleanupDisconnectedPeers();

    static unsigned long lastScanTick = 0;
    unsigned long now = millis();
    if (gPeers.size() < MAX_CONNECTIONS && (now - lastScanTick >= SCAN_INTERVAL_MS)) {
        lastScanTick = now;
        runScanCycle();
    }

    delay(50);
}
#else
#include <iostream>

int main() {
    std::cout << "File nay danh cho ESP32-S3 (Arduino/BLE headers khong co tren toolchain hien tai).\n";
    std::cout << "Hay chon board ESP32-S3 trong Arduino IDE / PlatformIO de nap va chay.\n";
    return 0;
}
#endif // ESP32_BLE_TOOLCHAIN_AVAILABLE