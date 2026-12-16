// A nonactivating panel lets the user keep working in the target app.
// Each line on stdin describes one view. stdout carries only button events.
import AppKit

struct Card: Decodable {
    let status, title, workspace, message: String
    let ticket: String?
    let step, total: Int?
    let retry: String?
    let checkApp: String?
}

struct Check: Encodable {
    let ticket: String
    let app: String?
}

final class Companion: NSObject, NSWindowDelegate {
    let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 364, height: 250),
                        styleMask: [.titled, .closable, .nonactivatingPanel],
                        backing: .buffered, defer: false)
    let heading = NSTextField(wrappingLabelWithString: "")
    let message = NSTextField(wrappingLabelWithString: "")
    let feedback = NSTextField(wrappingLabelWithString: "")
    let check = NSButton(title: "Check", target: nil, action: #selector(submit))
    let close = NSButton(title: "Stop", target: nil, action: #selector(finish))
    var card: Card?

    override init() {
        super.init()
        panel.title = "HarnessMM"
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.delegate = self
        check.target = self
        close.target = self
        check.bezelStyle = .rounded
        check.bezelColor = .controlAccentColor
        close.bezelStyle = .rounded
        heading.font = .systemFont(ofSize: 13, weight: .semibold)
        heading.textColor = .secondaryLabelColor
        message.font = .systemFont(ofSize: 17, weight: .medium)
        feedback.font = .systemFont(ofSize: 13)
        for view in [heading, message, feedback, close, check] {
            panel.contentView?.addSubview(view)
        }
    }

    func render(_ next: Card) {
        card = next
        panel.title = "HarnessMM · " + next.title
        let waiting = next.ticket != nil
        let progress = waiting ? "Step \(next.step ?? 0) of \(next.total ?? 0)" :
            (next.status == "done" ? "Complete" : "Stopped")
        heading.stringValue = progress + "    ·    " + next.workspace
        message.stringValue = next.message
        feedback.stringValue = waiting ? (next.retry ?? "Wait for the app to finish, then click Check.") : ""
        feedback.textColor = next.retry != nil ? .systemOrange : .secondaryLabelColor
        close.title = waiting ? "Stop" : "Close"
        close.frame = NSRect(x: 14, y: 12, width: 88, height: 32)
        check.frame = NSRect(x: 244, y: 12, width: 106, height: 32)
        check.isHidden = !waiting
        check.isEnabled = waiting

        let top = panel.isVisible ? NSPoint(x: panel.frame.minX, y: panel.frame.maxY)
            : NSPoint(x: (NSScreen.main?.visibleFrame.maxX ?? 800) - 388,
                      y: (NSScreen.main?.visibleFrame.maxY ?? 600) - 72)
        var y: CGFloat = 54
        for label in [feedback, message, heading] where !label.stringValue.isEmpty {
            let h = ceil(label.cell!.cellSize(forBounds: NSRect(x: 0, y: 0, width: 324, height: 2000)).height)
            label.frame = NSRect(x: 20, y: y, width: 324, height: h)
            y += h + 12
        }
        panel.setContentSize(NSSize(width: 364, height: y + 6))
        panel.setFrameTopLeftPoint(top)
        panel.orderFrontRegardless()
    }

    @objc func submit() {
        guard let current = card, let ticket = current.ticket else { return }
        card = nil
        check.isEnabled = false
        let app = current.checkApp.flatMap { id in
            NSRunningApplication.runningApplications(withBundleIdentifier: id)
                .first { $0.isFinishedLaunching && !$0.isTerminated }?.bundleIdentifier
        }
        guard var line = try? JSONEncoder().encode(Check(ticket: ticket, app: app)) else { finish(); return }
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    @objc func finish() { NSApp.terminate(nil) }
    func windowWillClose(_ notification: Notification) { finish() }
}

let application = NSApplication.shared
application.setActivationPolicy(.accessory)
let companion = Companion()
DispatchQueue.global().async {
    while let line = readLine() {
        guard let view = try? JSONDecoder().decode(Card.self, from: Data(line.utf8)) else { break }
        DispatchQueue.main.async { companion.render(view) }
    }
    DispatchQueue.main.async { companion.finish() }
}
application.run()
