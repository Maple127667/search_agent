export async function sourceFromFile(file) {
  return {
    uri: `browser-upload:///${encodeURIComponent(file.webkitRelativePath || file.name)}`,
    display_name: file.name,
    media_type: mediaType(file),
    kind: "file",
    content_base64: await fileAsBase64(file),
    metadata: {
      browser_last_modified: String(file.lastModified),
    },
  };
}

async function fileAsBase64(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const chunkSize = 0x8000;
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

function mediaType(file) {
  if (file.type) {
    return file.type;
  }
  const extension = file.name.toLowerCase().split(".").pop();
  return {
    docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    docm: "application/vnd.ms-word.document.macroEnabled.12",
    pdf: "application/pdf",
    xlsx: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    xlsm: "application/vnd.ms-excel.sheet.macroEnabled.12",
    xltx: "application/vnd.openxmlformats-officedocument.spreadsheetml.template",
    xltm: "application/vnd.ms-excel.template.macroEnabled.12",
    md: "text/markdown",
    markdown: "text/markdown",
    json: "application/json",
    txt: "text/plain",
  }[extension] || "application/octet-stream";
}
