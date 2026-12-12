import os, time, pyautogui, pyperclip

DONE_FILE = r"D:\App\xe\DONE.flag"
WAIT_MINUTES = 20  # Chu kỳ kiểm tra & đánh thức (phút)
RESUME_MSG = (
    "Kiểm tra D:\\App\\xe\\PROGRESS.md và chạy tiếp các phần chưa hoàn thành. "
    "Gặp chỗ cần quyết định thì tự chọn phương án tốt nhất và ghi vào REPORT.md, không dừng chờ. "
    "Chỉ tạo D:\\App\\xe\\DONE.flag khi 100% test và build .exe đã pass."
)

print("Di chuột vào đúng Ô NHẬP CHAT của Antigravity trong 5 giây...")
time.sleep(5)
chat_x, chat_y = pyautogui.position()
print(f"Đã khóa tọa độ ô chat: ({chat_x}, {chat_y}). Đang giám sát xuyên đêm...")

while not os.path.exists(DONE_FILE):
    time.sleep(WAIT_MINUTES * 60)
    if os.path.exists(DONE_FILE):
        break
    pyautogui.click(chat_x, chat_y)
    time.sleep(0.5)
    pyperclip.copy(RESUME_MSG)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.3)
    pyautogui.press("enter")
    print(f"[{time.strftime('%H:%M:%S')}] Đã gửi lệnh chạy tiếp.")

print("Phát hiện DONE.flag — Hoàn thành 100%!")