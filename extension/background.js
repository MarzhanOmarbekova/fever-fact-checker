// Right-click on selected text -> "Check facts": remember the text and open the popup.
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "check-facts", title: "Check facts: \"%s\"", contexts: ["selection"] });
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== "check-facts" || !info.selectionText) return;
  await chrome.storage.session.set({ pendingText: info.selectionText });
  try {
    await chrome.action.openPopup();
  } catch (e) {
    // Older Chrome versions can't open the popup from here: show a badge so the user clicks the icon.
    chrome.action.setBadgeText({ text: "1" });
  }
});
