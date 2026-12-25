// Captures everything the Mac plays (any app, e.g. Spotify) with a Core Audio process tap (macOS 14.4+; no driver
// needed, playback is not changed) and sends it as mono float32 to 127.0.0.1:<port>. First 4 bytes: sample rate
// (UInt32, little endian). Ends when the connection closes. Built and started by live_engine.py as a small app
// bundle, so macOS asks once for "System Audio Recording" in this app's own name.
import AudioToolbox
import CoreAudio
import Foundation

func check(_ s: OSStatus, _ what: String) {
    if s != noErr { FileHandle.standardError.write("\(what): \(s)\n".data(using: .utf8)!); exit(1) }
}

guard CommandLine.arguments.count > 1, let port = UInt16(CommandLine.arguments[1]) else { exit(2) }

// ── Connection to the viewer server ─────────────────────────────────────────
let sock = socket(AF_INET, SOCK_STREAM, 0)
var addr = sockaddr_in()
addr.sin_family = sa_family_t(AF_INET)
addr.sin_port = port.bigEndian
addr.sin_addr.s_addr = inet_addr("127.0.0.1")
let connected = withUnsafePointer(to: &addr) {
    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
}
if connected != 0 { exit(3) }
signal(SIGPIPE, SIG_IGN)

// ── Tap on all processes, mixed to mono ─────────────────────────────────────
let desc = CATapDescription(monoGlobalTapButExcludeProcesses: [])
desc.uuid = UUID()
desc.isPrivate = true
desc.muteBehavior = .unmuted
var tap = AudioObjectID(kAudioObjectUnknown)
check(AudioHardwareCreateProcessTap(desc, &tap), "create tap")

var format = AudioStreamBasicDescription()
var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
var prop = AudioObjectPropertyAddress(mSelector: kAudioTapPropertyFormat, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
check(AudioObjectGetPropertyData(tap, &prop, 0, nil, &size, &format), "tap format")

// A private aggregate device that contains only the tap delivers its samples.
let spec: [String: Any] = [
    kAudioAggregateDeviceNameKey: "Pattern Live", kAudioAggregateDeviceUIDKey: UUID().uuidString,
    kAudioAggregateDeviceIsPrivateKey: true, kAudioAggregateDeviceTapAutoStartKey: true,
    kAudioAggregateDeviceTapListKey: [[kAudioSubTapUIDKey: desc.uuid.uuidString, kAudioSubTapDriftCompensationKey: true]],
]
var device = AudioObjectID(kAudioObjectUnknown)
check(AudioHardwareCreateAggregateDevice(spec as CFDictionary, &device), "aggregate device")

var rate = UInt32(format.mSampleRate).littleEndian
_ = withUnsafeBytes(of: &rate) { send(sock, $0.baseAddress, 4, 0) }

let queue = DispatchQueue(label: "send")
var io: AudioDeviceIOProcID?
check(AudioDeviceCreateIOProcIDWithBlock(&io, device, nil) { _, input, _, _, _ in
    let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
    guard let b = list.first, let data = b.mData, b.mDataByteSize > 0 else { return }
    let ch = max(1, Int(b.mNumberChannels))
    let n = Int(b.mDataByteSize) / 4 / ch
    let p = data.assumingMemoryBound(to: Float.self)
    var mono = [Float](repeating: 0, count: n)
    for i in 0..<n { for c in 0..<ch { mono[i] += p[i * ch + c] / Float(ch) } }
    queue.async {
        let ok = mono.withUnsafeBytes { send(sock, $0.baseAddress, $0.count, 0) }
        if ok < 0 { // viewer stopped
            AudioDeviceStop(device, io)
            AudioHardwareDestroyAggregateDevice(device)
            AudioHardwareDestroyProcessTap(tap)
            exit(0)
        }
    }
}, "io proc")
check(AudioDeviceStart(device, io), "start")
RunLoop.main.run()
