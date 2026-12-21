const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, HeadingLevel, PageBreak, Header, Footer, PageNumber, WidthType,
  ShadingType, BorderStyle, LevelFormat, TabStopType, TabStopPosition, PositionalTab, PositionalTabAlignment, PositionalTabRelativeTo, PositionalTabLeader, NumberFormat,
} = require("docx");

const R = JSON.parse(fs.readFileSync(path.join(__dirname, "results.json"), "utf8"));
const PAGES = fs.existsSync(path.join(__dirname, "pages.json"))
  ? JSON.parse(fs.readFileSync(path.join(__dirname, "pages.json"), "utf8")) : {};
const FIG = (f) => path.join(__dirname, "fig", f);
const FONT = "Times New Roman";
const GREEN = "000000";
const OUTLINE = [];

// ---------- team (placeholders highlighted in yellow) ----------
const TEAM = [
  { name: "Ansh Jindal", id: "58412" },
  { name: "Vikas Rajput", id: "58437" },
  { name: "Robin Singh", id: "58455" },
  { name: "Prachi Kumari", id: "58471" },
];
const GROUP = "XX";
const GUIDE = "Dr. Ashok Kumar";
const GUIDE_DESIG = "Assistant Professor";
const TITLE = "PLANT DISEASE DETECTION USING MACHINE LEARNING";
const SUBTITLE = "A Deep Learning (ResNet-18) Based Leaf Disease Detection System with Web Application";

// ---------- helpers ----------
const t = (text, o = {}) => new TextRun({ text, font: FONT, size: o.size || 24, bold: o.bold, italics: o.italics, color: o.color, highlight: o.hl ? "yellow" : undefined });
const P = (runs, o = {}) => new Paragraph({
  children: (Array.isArray(runs) ? runs : [runs]).map(r => typeof r === "string" ? t(r, o) : r),
  alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { before: o.before ?? 0, after: o.after ?? 160, line: o.line ?? 360, lineRule: "auto" },
  indent: o.indent, keepNext: o.keepNext, pageBreakBefore: o.pageBreak,
});
const C = (text, o = {}) => P(text, { ...o, align: AlignmentType.CENTER });
const blank = (n = 1) => Array.from({ length: n }, () => new Paragraph({ children: [t("")] }));
const pb = () => new Paragraph({ children: [new PageBreak()] });
let chapNo = 0;
// H1 starts a new section; header shows the section name at top right
const H1 = (text, o = {}) => {
  const num = o.chapter ? ++chapNo : null;
  if (!o.noIndex) OUTLINE.push({ type: "h1", text, num, appendix: o.appendix, front: o.front });
  return { __h1: num ? `Chapter ${num}` : (o.appendix ? `Appendix ${o.appendix}` : ""), group: o.front ? "roman" : "arabic",
    p: new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text, font: FONT })] }) };
};
const CH = (text) => H1(text, { chapter: true });
const H2 = (text) => (OUTLINE.push({ type: "h2", text }), new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text, font: FONT })] }));
const H3 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text, font: FONT })] });
// label + text paragraph: "Label: rest"
const LP = (label, rest) => P([t(label + ": ", { bold: true }), t(rest)]);
const bullet = (text, label) => new Paragraph({
  numbering: { reference: "bullets", level: 0 },
  spacing: { after: 100, line: 340, lineRule: "auto" }, alignment: AlignmentType.JUSTIFIED,
  children: label ? [t(label + ": ", { bold: true }), t(text)] : [t(text)],
});
const numbered = (text, ref = "nums") => new Paragraph({
  numbering: { reference: ref, level: 0 }, spacing: { after: 100, line: 340, lineRule: "auto" },
  children: [t(text)],
});
let figNo = 0, tabNo = 0;
function img(file, widthPx, caption) {
  const buf = fs.readFileSync(FIG(file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  figNo++; OUTLINE.push({ type: "fig", text: `Figure ${figNo}: ${caption}` });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
      children: [t(`Figure ${figNo}: ${caption}`, { bold: true, size: 22 })] }),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 6, color: "777777" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, caption, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, head) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: undefined,
    margins: { top: o.tight ? 15 : 60, bottom: o.tight ? 15 : 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: o.center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [t(String(text), { bold: head || (o.boldFirst && false), size: o.size || 22 })] })],
  });
  const out = [];
  if (caption) {
    tabNo++; OUTLINE.push({ type: "tab", text: `Table ${tabNo}: ${caption}` });
    out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
      children: [t(`Table ${tabNo}: ${caption}`, { bold: true, size: 22 })] }));
  }
  out.push(new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false)) }))],
  }));
  out.push(new Paragraph({ children: [t("")], spacing: { after: 120 } }));
  return out;
}
const code = (src) => src.replace(/\t/g, "    ").split("\n").map(line => new Paragraph({
  spacing: { after: 0, line: 240, lineRule: "auto" },
  children: [new TextRun({ text: line.length ? line : " ", font: "Courier New", size: 17 })],
}));
const pct = (x) => (x * 100).toFixed(2) + "%";

// ---------- FRONT MATTER ----------
const front = [];
// Cover
front.push(...blank(2),
  C(t("TIT-495B", { size: 32, bold: true })),
  ...blank(1),
  C(t("Plant Disease Detection", { size: 56, bold: true, color: GREEN }), { after: 0, line: 276 }),
  C(t("Using Machine Learning", { size: 56, bold: true, color: GREEN }), { line: 276 }),
  C(t("Major Project", { size: 36, bold: true })),
  ...blank(3),
);
front.push(new Table({
  width: { size: 9000, type: WidthType.DXA }, columnWidths: [5000, 4000], alignment: AlignmentType.CENTER,
  borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE }, insideHorizontal: { style: BorderStyle.NONE }, insideVertical: { style: BorderStyle.NONE } },
  rows: [new TableRow({ children: [
    new TableCell({ width: { size: 5000, type: WidthType.DXA }, children: [
      new Paragraph({ spacing: { after: 160 }, children: [t("Presented By: (Group ", { bold: true, size: 28 }), t(GROUP, { bold: true, size: 28, hl: true }), t(")", { bold: true, size: 28 })] }),
      ...TEAM.map(m => new Paragraph({ spacing: { after: 100 }, children: [t(`${m.name} – `, { size: 28 }), t(m.id, { size: 28, hl: true })] })),
    ] }),
    new TableCell({ width: { size: 4000, type: WidthType.DXA }, children: [
      new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 160 }, children: [t("Project Guide:", { bold: true, size: 28 })] }),
      new Paragraph({ alignment: AlignmentType.RIGHT, children: [t(GUIDE, { size: 28 })] }),
    ] }),
  ] })],
}));
front.push(pb());

// Title page
front.push(...blank(1),
  C(t(TITLE, { size: 32, bold: true })),
  C(t("A Project Report", { size: 26, italics: true })),
  C(t("Submitted in the partial fulfilment of the Requirements", { size: 24 }), { after: 0 }),
  C(t("for the award of Degree of", { size: 24 })),
  C(t("BACHELOR OF TECHNOLOGY IN INFORMATION TECHNOLOGY", { size: 26, bold: true })),
  ...blank(1),
  C(t("SUBMITTED BY:", { size: 26, bold: true })),
  ...TEAM.map(m => C([t(`${m.name} (`), t(m.id, { hl: true }), t(")")], { after: 60 })),
  ...blank(1),
  C(t("Under the guidance of", { size: 24, italics: true })),
  C(t(`${GUIDE}, ${GUIDE_DESIG}`, { size: 26, bold: true })),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 360 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG("logo.png")), transformation: { width: 150, height: 155 } })] }),
  C(t("DEPARTMENT OF INFORMATION TECHNOLOGY", { size: 26, bold: true }), { after: 0 }),
  C(t("COLLEGE OF TECHNOLOGY", { size: 26, bold: true }), { after: 0 }),
  C(t("GOVIND BALLABH PANT UNIVERSITY OF AGRICULTURE AND TECHNOLOGY,", { size: 24, bold: true }), { after: 0 }),
  C(t("PANTNAGAR - 263145, DISTRICT - UDHAM SINGH NAGAR (UTTARAKHAND)", { size: 24, bold: true })),
  pb(),
);

// Certificate
front.push(C(t("CERTIFICATE", { size: 36, bold: true, color: GREEN }), { after: 360 }),
  P([t("This is to certify that the project entitled "), t("“Plant Disease Detection Using Machine Learning”", { bold: true }), t(" which is submitted by:")]),
  ...table(["Group Members", "ID No."], TEAM.map(m => [m.name, m.id]), [4500, 2500]),
  P("is a record of the students’ own work carried out by them in the partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Information Technology, College of Technology, Govind Ballabh Pant University of Agriculture & Technology, Pantnagar."),
  ...blank(4),
);
front.push(new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
  children: [t("________________"), t("\t________________")] }),
  new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [t(GUIDE, { bold: true }), t("\tDr. Hardwari Lal Mandoria", { bold: true })] }),
  new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [t("(Project Guide)"), t("\t(Head of Department)")] }),
  pb());

// Acknowledgement
const ACKS = [];
OUTLINE.push({ type: "h1", text: "ACKNOWLEDGEMENT", front: true });
ACKS.push(
  C(t("DEPARTMENT OF INFORMATION TECHNOLOGY", { bold: true }), { after: 0 }),
  C(t("COLLEGE OF TECHNOLOGY", { bold: true }), { after: 0 }),
  C(t("GOVIND BALLABH PANT UNIVERSITY OF AGRICULTURE AND TECHNOLOGY,", { bold: true }), { after: 0 }),
  C(t("PANTNAGAR - 263145, DISTRICT UDHAM SINGH NAGAR (UTTARAKHAND)", { bold: true }), { after: 300 }),
  C(t("ACKNOWLEDGEMENT", { size: 36, bold: true, color: GREEN }), { after: 300 }),
  P("The completion of this project is not the end of a task but the beginning of a learning experience whose value cannot be measured in numbers. The effort we put into this project and report would not have been fruitful without the people around us who encouraged and supported us throughout."),
  P("We are highly indebted to Dr. Lokesh Varshney, Dean, College of Technology, and Dr. Hardwari Lal Mandoria, Head of Department, Information Technology, for providing us a platform to learn and excel. We express our deepest gratitude to " + GUIDE + ", " + GUIDE_DESIG + ", Department of Information Technology, our mentor for this project, for his valuable guidance, precious time and constant encouragement. His knowledge and experience were of the utmost value to us. We are also thankful to the laboratory staff for their co-operation whenever we needed access to the department’s facilities."),
  P("We gratefully acknowledge all the faculty members of the Department of Information Technology, Er. Rajesh Singh (Asst. Prof.), Dr. B. K. Pandey (Asst. Prof.), Dr. Shri Prakash Dwivedi (Asst. Prof.), Er. Govind Verma (Asst. Prof.), Er. Sanjay Joshi (Asst. Prof.) and Dr. Shikha Goswami (Asst. Prof.), College of Technology, Govind Ballabh Pant University of Agriculture and Technology, Pantnagar, for their constant support during the project."),
  pb(),
  ...blank(2),
  ...table(["GROUP MEMBERS", "ID NO.", "SIGNATURE"], TEAM.map(m => [m.name.toUpperCase(), m.id, ""]).map(r => r), [3800, 2000, 3200], null, { size: 26 }),
);

// ---------- BODY ----------
const cnn = R.cnn, rf = R.rf;
const HINDI = { ascii: "Nirmala UI", hAnsi: "Nirmala UI", cs: "Nirmala UI", eastAsia: "Nirmala UI" };
const hi = (text, o = {}) => new TextRun({ text, font: HINDI, size: o.size || 24, sizeComplexScript: o.size || 24, bold: o.bold, boldComplexScript: o.bold });

// ===== FRONT MATTER WITH ROMAN PAGE NUMBERS =====
const ABS = [H1("ABSTRACT", { front: true })];
ABS.push(
  P("Plant diseases cause heavy losses to farmers every year. In India, most farmers identify diseases by looking at the leaves themselves or by asking an expert, which is slow and often not available in villages. By the time the disease is recognised, it has usually spread to a large part of the field."),
  P(`In this project we built a Plant Disease Detection system that takes a photo of a leaf and tells whether the leaf is Healthy or has Blight or Leaf Spot. We used ${R.total_images.toLocaleString("en-IN")} leaf images of tomato and potato from the public PlantVillage dataset. We compared two approaches: (1) a classical machine-learning baseline that uses colour histograms with a Random Forest classifier, and (2) a deep learning model, ResNet-18, which is a Convolutional Neural Network (CNN) with residual connections.`),
  P([t("On the unseen test set, the "), t(`ResNet-18 model achieved ${pct(cnn.accuracy)} accuracy`, { bold: true }), t(` and a macro F1-score of ${cnn.macro_f1.toFixed(2)}, compared with ${pct(rf.accuracy)} for the Random Forest baseline.`)]),
  P("The trained model is wrapped in a simple Flask web application. A user selects the crop, uploads a leaf photo and gets the predicted disease with a confidence score, a Grad-CAM heatmap that highlights the infected area, and precautions and treatment measures in both English and Hindi. The app also checks the photo quality first (blur, brightness and whether the image is actually a leaf) and warns the user when the model is not confident."),
  P([t("Keywords: ", { bold: true }), t("Plant disease detection, Machine learning, Deep learning, CNN, ResNet-18, Random Forest, Grad-CAM, Flask, PlantVillage.", { italics: true })]),
);
const ABBR = [H1("ABBREVIATIONS", { front: true }),
  ...table(["Abbreviation", "Full Form"], [
    ["AdamW", "Adam optimizer with decoupled Weight decay"], ["AI", "Artificial Intelligence"], ["API", "Application Programming Interface"],
    ["BN", "Batch Normalisation"], ["CNN", "Convolutional Neural Network"], ["CPU", "Central Processing Unit"], ["CSS", "Cascading Style Sheets"],
    ["DL", "Deep Learning"], ["F1", "F1-score (harmonic mean of precision and recall)"], ["GPU", "Graphics Processing Unit"],
    ["Grad-CAM", "Gradient-weighted Class Activation Mapping"], ["HTML", "HyperText Markup Language"], ["JSON", "JavaScript Object Notation"],
    ["KVK", "Krishi Vigyan Kendra"], ["ML", "Machine Learning"], ["ONNX", "Open Neural Network Exchange"], ["PDF", "Portable Document Format"],
    ["PIL", "Python Imaging Library (Pillow)"], ["ReLU", "Rectified Linear Unit"], ["ResNet", "Residual Network"],
    ["REST", "Representational State Transfer"], ["RF", "Random Forest"], ["RGB", "Red, Green, Blue"], ["TFLite", "TensorFlow Lite"], ["UI", "User Interface"],
  ], [2600, 6200], null, { tight: true }),
];

// ===== CHAPTERS =====
const B = [];
// ---- Chapter 1
B.push(CH("INTRODUCTION"));
B.push(H2("1.1 Introduction"),
  P("Agriculture is the backbone of the Indian economy and provides a living to more than half of the country’s population. One of the biggest problems farmers face is plant disease. Diseases such as early blight, late blight and bacterial spot can destroy a large part of a crop if they are not caught early."),
  P("Machine learning, and especially deep learning, has become very good at recognising patterns in images. A Convolutional Neural Network (CNN) can learn to see the small spots, colour changes and patches on a leaf that indicate a disease. This project uses this idea to build a tool that can detect leaf diseases from a simple photograph and tell the farmer what to do next."),
  H2("1.2 Existing System"),
  P("Today, plant diseases are mostly identified in the following ways:"),
  bullet("The farmer looks at the leaves and decides based on personal experience. This depends heavily on the farmer’s knowledge and is often wrong for diseases that look alike.", "Manual inspection"),
  bullet("The farmer visits a Krishi Vigyan Kendra (KVK), an agriculture officer or a plant pathology lab. This is accurate but slow, costs time and money, and experts are not available in every village.", "Expert consultation"),
  bullet("Some mobile apps identify crop diseases from photos, but many need a fast internet connection, work mainly in English, and do not explain why they gave a result.", "Mobile apps"),
  bullet("Many academic projects train a small CNN in a notebook and report only accuracy. They usually have no separate test set, no check of photo quality and no application a farmer can use.", "Basic ML/CNN projects"),
  H2("1.3 Role of Technology Used"),
  bullet("Learns the visual patterns of each disease from thousands of labelled leaf images.", "Machine learning and deep learning"),
  bullet("ResNet-18 extracts features such as spots, colour and texture automatically from the raw image.", "Convolutional Neural Network"),
  bullet("Grad-CAM shows which part of the leaf the model looked at, so the result can be trusted and checked.", "Explainable AI"),
  bullet("A Flask web application lets anyone use the model from a phone or laptop browser.", "Web technology"),
  H2("1.4 Aim and Scope of the Project"),
  P("The aim of this project is to build a reliable and easy-to-use system that identifies plant leaf diseases from images using machine learning, and gives the farmer simple advice on what to do next."),
  bullet("The system classifies leaves into three classes: Healthy, Blight and Leaf Spot."),
  bullet("It is trained on tomato and potato leaves. The web app also offers crop-specific advice for sugarcane."),
  bullet("It works through a web browser on a laptop or mobile phone, so no special hardware is needed."),
  bullet("The same pipeline can be extended to more crops and diseases by adding more labelled images."),
);
// ---- Chapter 2
B.push(CH("REVIEW OF LITERATURE"));
B.push(H2("2.1 Literature Survey"),
  P("Many researchers have used machine learning and deep learning for plant disease detection. Some important works that guided our project are summarised below."),
  ...table(["Author(s) & Year", "Method", "Key Finding"], [
    ["Hughes & Salathé (2015)", "PlantVillage dataset", "Released a large open dataset of leaf images for disease research."],
    ["Mohanty et al. (2016)", "AlexNet, GoogLeNet (CNN)", "CNNs reached about 99% accuracy on PlantVillage images."],
    ["Ferentinos (2018)", "VGG and other CNNs", "Deep CNNs achieved very high accuracy on 58 plant–disease classes."],
    ["Too et al. (2019)", "Fine-tuned VGG, ResNet, DenseNet", "Fine-tuned deep models clearly beat shallow models."],
    ["He et al. (2016)", "ResNet (residual networks)", "Skip connections allow deeper networks to train well."],
    ["Selvaraju et al. (2017)", "Grad-CAM", "Heatmaps show which part of the image the CNN used for its decision."],
    ["Guo et al. (2017)", "Temperature scaling", "Modern neural networks need calibration for reliable confidence scores."],
  ], [2400, 2800, 4200], "Summary of related work"),
  H2("2.2 Limitations of Existing Systems"),
  bullet("Manual inspection is slow and depends on the farmer’s experience; diseases with similar symptoms are often confused."),
  bullet("Expert and laboratory diagnosis is accurate but not available quickly in rural areas."),
  bullet("Most research models are tested only on clean lab images and are not turned into a usable application."),
  bullet("Few systems explain their prediction or warn the user when a photo is blurry, dark or not a leaf."),
  bullet("Advice is often only in English, which many farmers cannot read comfortably."),
  H2("2.3 Proposed System"),
  P("We propose a machine-learning-based Plant Disease Detection system with the following parts:"),
  bullet("Takes a leaf photo from a phone or laptop through a simple web page.", "Input"),
  bullet("Rejects images that are too small, blurry, dark or not a leaf before prediction.", "Image quality check"),
  bullet("A ResNet-18 CNN classifies the leaf as Healthy, Blight or Leaf Spot. A colour-histogram Random Forest is used as a baseline for comparison.", "Prediction"),
  bullet("Calibrated confidence scores and a Grad-CAM heatmap show how sure the model is and where it looked.", "Explanation"),
  bullet("Crop-specific precautions and measures in English and Hindi, with read-aloud and download options.", "Advice"),
  ...img("workflow.png", 560, "Block diagram of the proposed system"),
  H2("2.4 Advantages of the Proposed System"),
  bullet("Farmers can check a leaf as soon as they see a change, before the disease spreads.", "Early detection"),
  bullet("Only a phone camera and a browser are needed; no lab test or expert visit.", "Low cost"),
  bullet("Simple upload screen, clear result and advice in Hindi.", "Easy to use"),
  bullet("Grad-CAM shows why the model made its decision, which builds trust.", "Explainable"),
  bullet("The quality check and confidence warning reduce wrong advice from bad photos.", "Safer predictions"),
  bullet("Treating only the affected plants reduces pesticide use.", "Environment-friendly"),
  bullet("New crops and diseases can be added by adding images and retraining.", "Scalable"),
);
// ---- Chapter 3
B.push(CH("PROBLEM SPECIFICATION"));
B.push(H2("3.1 Existing Problem"),
  P([t("Problem statement: ", { bold: true }), t("To design a system that can automatically detect whether a plant leaf is healthy or diseased (blight or leaf spot) from a photograph, and suggest suitable precautions, so that farmers can act early.")]),
  bullet("By the time the symptoms are clearly visible to the eye, the disease has often already spread.", "Late detection"),
  bullet("Plant pathology labs and agricultural experts are not easily available in rural areas, and visiting them takes time and money.", "Lack of experts"),
  bullet("Many diseases look similar (for example, early blight and target spot), so wrong identification leads to wrong treatment.", "Similar-looking symptoms"),
  bullet("Without a correct diagnosis, farmers often spray pesticides on the whole field, which costs money and harms the soil and environment.", "Overuse of pesticides"),
  P("Studies estimate that pests and diseases cause roughly 20–40% loss in the yield of major crops worldwide (Savary et al., 2019). Early and correct detection can save a large part of this loss and also reduce unnecessary chemical use."),
  H2("3.2 Objectives of the Project"),
  numbered("To collect and prepare a labelled dataset of healthy and diseased leaf images."),
  numbered("To build a simple machine-learning baseline (colour histogram + Random Forest) for comparison."),
  numbered("To train a deep learning model (ResNet-18 CNN) that classifies leaves into Healthy, Blight and Leaf Spot."),
  numbered("To evaluate both models using accuracy, precision, recall, F1-score and the confusion matrix."),
  numbered("To explain the model’s decision using Grad-CAM heatmaps."),
  numbered("To build a user-friendly web application that gives the prediction, confidence and treatment advice in English and Hindi."),
  H2("3.3 General Requirements"),
  H3("3.3.1 Hardware Requirements"),
  ...table(["Component", "Minimum Requirement"], [
    ["Processor", "Intel Core i3 / AMD Ryzen 3 or above (a GPU is optional and speeds up training)"],
    ["RAM", "8 GB"],
    ["Storage", "5 GB free space for the dataset, model and libraries"],
    ["User device", "Any smartphone or computer with a camera and a web browser"],
  ], [2600, 6200], "Hardware requirements"),
  H3("3.3.2 Software Requirements"),
  ...table(["Component", "Technology", "Use in Project"], [
    ["Operating system", "Windows / Linux / macOS", "Development and running the app"],
    ["Language", "Python 3", "All code"],
    ["Deep Learning", "PyTorch, Torchvision", "ResNet-18 model, training, data loading"],
    ["Classical ML", "Scikit-learn", "Random Forest baseline and evaluation metrics"],
    ["Image Processing", "Pillow (PIL), NumPy", "Reading images, resizing, quality checks"],
    ["Visualisation", "Matplotlib", "Accuracy/loss graphs, confusion matrix, Grad-CAM"],
    ["Web Backend", "Flask", "Upload API and prediction service"],
    ["Web Frontend", "HTML, CSS, JavaScript", "User interface"],
    ["Version Control", "Git and GitHub", "Team collaboration"],
  ], [2300, 2800, 3700], "Software requirements"),
  H3("3.3.3 Functional Requirements"),
  bullet("The user must be able to select a crop and language and upload one or more leaf photos."),
  bullet("The system must reject poor-quality or non-leaf images with a clear message."),
  bullet("The system must predict the class (Healthy, Blight or Leaf Spot) with a confidence score for each class."),
  bullet("The system must show a Grad-CAM heatmap and crop-specific precautions and measures."),
  bullet("The user must be able to listen to or download the advisory and view previous scans."),
  H3("3.3.4 Non-Functional Requirements"),
  bullet("A prediction should be returned within a few seconds on a normal computer.", "Performance"),
  bullet("The interface should be simple enough for a farmer with no technical knowledge.", "Usability"),
  bullet("The model should reach at least 90% accuracy on unseen test images.", "Accuracy"),
  bullet("The system should warn the user instead of guessing when it is not confident.", "Reliability"),
  bullet("It should be possible to add new crops and diseases by retraining with more images.", "Scalability"),
);
// ---- Chapter 4
B.push(CH("IMPLEMENTATION"));
B.push(H2("4.1 Project Timeline"),
  P("The project was completed in phases over the semester. The Gantt chart below shows the main activities and when each was carried out."),
  ...img("gantt.png", 580, "Project timeline (Gantt chart)"),
  H2("4.2 System Design"),
  P("The overall workflow of the project is shown in the block diagram in Chapter 2. The code is divided into small modules, each with one job:"),
  ...table(["File", "What It Does"], [
    ["prepare_data.py", "Splits raw images into train (70%), validation (15%) and test (15%) folders"],
    ["train_baseline.py", "Extracts RGB colour histograms and trains the Random Forest baseline"],
    ["train_cnn.py", "Trains the ResNet-18 CNN and saves the best model"],
    ["evaluate.py", "Prints precision, recall, F1-score and saves the confusion matrix"],
    ["predict.py", "Predicts the class of a single image from the command line"],
    ["calibration.py", "Temperature scaling so the confidence score is reliable"],
    ["gradcam.py", "Creates the Grad-CAM heatmap overlay"],
    ["quality_guard.py", "Checks image size, blur, brightness and whether it is a leaf"],
    ["app.py + index.html", "Flask web application and user interface"],
  ], [2600, 6200], "Project modules"),
  P("When a user uploads a photo, it passes through the following prediction pipeline:"),
  ...img("prediction_pipeline.png", 580, "Prediction pipeline of the web application"),
  H2("4.3 Use Case Design"),
  P("The use case diagram shows how the two types of users interact with the system. The Farmer/User uses the web application to get a diagnosis, while the Developer/Admin prepares data, trains the models and deploys the application."),
  ...img("use_case.png", 540, "Use case diagram"),
  ...table(["Actor", "Use Case", "Description"], [
    ["Farmer / User", "Upload leaf photo(s)", "Selects crop and language and uploads one or more photos"],
    ["Farmer / User", "Get disease prediction", "Receives the class and confidence; includes the image quality check"],
    ["Farmer / User", "View heatmap and advice", "Sees the Grad-CAM heatmap and crop-specific precautions"],
    ["Farmer / User", "Listen / download advisory", "Hears the advice aloud or saves it as a text file"],
    ["Developer / Admin", "Train and evaluate models", "Prepares the dataset, trains ResNet-18 and the baseline, checks metrics"],
    ["Developer / Admin", "Deploy web application", "Runs the Flask app with the trained model"],
  ], [2200, 2600, 4000], "Use case descriptions"),
  H2("4.4 Dataset Collection"),
  P("We used the PlantVillage dataset (Hughes & Salathé, 2015), an open dataset of more than 54,000 leaf images across 38 crop–disease classes. The images are colour photos of single leaves taken on a plain background. We selected tomato and potato images and grouped them into three classes that a farmer can easily understand:"),
  ...table(["Our Class", "Original PlantVillage Classes", "Images"], [
    ["Blight", "Potato Early blight, Potato Late blight, Tomato Early blight, Tomato Late blight", "1,000"],
    ["Healthy", "Potato healthy, Tomato healthy", "1,000"],
    ["Leaf Spot", "Tomato Septoria leaf spot, Tomato Bacterial spot, Tomato Target spot", "1,000"],
    ["Total", "9 original classes", R.total_images.toLocaleString("en-IN")],
  ], [1700, 5800, 1300], "Classes used in this project"),
  P("We took an equal number of images (1,000) for each class. A balanced dataset makes sure the model does not become biased towards one class."),
  ...img("dataset_samples.png", 540, "Sample leaf images from the dataset"),
  ...img("class_distribution.png", 420, "Images per class in the final dataset"),
  H2("4.5 Data Preprocessing"),
  LP("Image resizing", `Every image is resized to ${R.img_size} × ${R.img_size} pixels so that all inputs to the network have the same shape.`),
  LP("Normalisation", "Pixel values are scaled from 0–255 to 0–1 and then normalised using the standard ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). This helps the network train faster and more stably."),
  LP("Data augmentation", "To make the model robust to different camera angles and lighting, training images are randomly flipped horizontally, rotated by up to ±15° and changed in brightness and contrast by up to ±15% every time they are used."),
  LP("Data splitting", "The dataset is split class-wise using a fixed random seed (42), so the result is reproducible:"),
  ...table(["Split", "Purpose", "Share", "Images"], [
    ["Training", "Used to learn the model weights", "70%", "2,100"],
    ["Validation", "Used to pick the best epoch", "15%", "450"],
    ["Test", "Used only once, for the final result", "15%", "450"],
  ], [1800, 4000, 1200, 1800], "Train / validation / test split"),
  H2("4.6 Model Architecture"),
  H3("4.6.1 Baseline: Colour Histogram + Random Forest"),
  P("Each image is converted into a colour histogram: for each of the Red, Green and Blue channels we count how many pixels fall into 16 brightness ranges. This gives 48 numbers per image. A Random Forest with 150 decision trees is then trained on these numbers. Diseased leaves have more brown and yellow pixels, so colour alone already gives a reasonable result."),
  H3("4.6.2 Convolutional Neural Network (CNN)"),
  P("A CNN learns features directly from the image. Early layers learn simple things like edges and colours; deeper layers combine them into spots, patches and leaf textures. The main building blocks are:"),
  bullet("Slides small filters over the image to detect patterns.", "Convolution layer"),
  bullet("Keeps positive values and sets negative values to zero, which adds non-linearity.", "ReLU activation"),
  bullet("Reduces the size of the feature maps and keeps the strongest signals.", "Pooling layer"),
  bullet("Keeps the values in each layer in a stable range so training is faster.", "Batch normalisation"),
  bullet("Gives the final scores for each class; Softmax converts them into probabilities.", "Fully connected + Softmax"),
  H3("4.6.3 ResNet-18"),
  P("ResNet-18 (He et al., 2016) is an 18-layer CNN. Its key idea is the residual or skip connection: the input of a block is added directly to its output. This lets the gradient flow easily through the network, so deeper networks can be trained without the accuracy dropping."),
  ...img("residual_block.png", 260, "Residual (skip) connection in ResNet"),
  ...table(["Stage", "Layers", "Output Channels"], [
    ["Input", "Leaf image (RGB)", "3"],
    ["Conv1", "7×7 convolution, stride 2 + BatchNorm + ReLU + 3×3 max-pool", "64"],
    ["Layer 1", "2 residual blocks (3×3 conv)", "64"],
    ["Layer 2", "2 residual blocks (3×3 conv)", "128"],
    ["Layer 3", "2 residual blocks (3×3 conv)", "256"],
    ["Layer 4", "2 residual blocks (3×3 conv)", "512"],
    ["Head", "Global average pooling + fully connected layer", "3 classes"],
  ], [1700, 5300, 1800], "ResNet-18 layer structure"),
  P(`ResNet-18 has about ${R.params_m} million parameters. The final fully connected layer of the original network (1000 ImageNet classes) is replaced with a new layer that outputs our 3 classes. Our training script can also start from weights pretrained on ImageNet (transfer learning). For the results in this report, the model was trained from scratch (random starting weights) on a CPU, which shows that the model learns leaf diseases on its own.`),
  H2("4.7 Model Training"),
  ...table(["Hyper-parameter", "Value"], [
    ["Image size", `${R.img_size} × ${R.img_size}`], ["Batch size", "32"], ["Epochs", String(R.epochs)],
    ["Optimizer", "AdamW (weight decay 1e-4)"], ["Learning rate", "One-cycle schedule, max 0.002"],
    ["Loss function", "Categorical cross-entropy"], ["Model selection", "Epoch with best validation accuracy"],
    ["Initial weights", "Random (trained from scratch)"], ["Hardware", "CPU (no GPU)"], ["Training time", `about ${R.train_minutes} minutes`],
  ], [3800, 5000], "Training settings"),
  LP("Loss function", "Cross-entropy loss measures how far the predicted probabilities are from the true label. It is the standard loss for multi-class classification."),
  LP("Optimizer", "AdamW adjusts the learning rate of each weight automatically and adds weight decay, which helps prevent overfitting."),
  LP("Learning-rate schedule", "The one-cycle schedule first increases and then slowly decreases the learning rate, so the model learns quickly at the start and settles smoothly at the end."),
  LP("Best model saving", "After every epoch the model is checked on the validation set, and the weights with the highest validation accuracy are saved."),
  H2("4.8 Web Application Development"),
  P("The trained model is served through a Flask web application. The user does not need any technical knowledge:"),
  numbered("Open the web page and select the crop (General, Tomato or Potato) and language (English or Hindi).", "steps"),
  numbered("Upload or capture a photo of the leaf.", "steps"),
  numbered("The app checks the photo quality and rejects images that are too small, too dark, blurry or not a leaf.", "steps"),
  numbered("The model predicts the class and shows the confidence for every class.", "steps"),
  numbered("A Grad-CAM heatmap shows the infected area.", "steps"),
  numbered("Precautions and recommended measures are shown, specific to the selected crop.", "steps"),
  P("Other features of the application:"),
  bullet("Warns the user when confidence is below 60% and asks for a clearer photo.", "Low-confidence warning"),
  bullet("Advice in English and Hindi, with read-aloud (text-to-speech) for farmers who cannot read easily.", "Bilingual and voice"),
  bullet("Several leaf photos from one field can be uploaded together to get a summary for the whole plot.", "Batch (plot) analysis"),
  bullet("The advisory can be downloaded as a text file; previous scans are saved in the browser.", "Download and history"),
  bullet("The /predict, /health and /metrics endpoints return JSON, so a mobile app can use the same backend later.", "REST API"),
);
// ---- Chapter 5
B.push(CH("RESULT AND DISCUSSION"));
B.push(H2("5.1 Overview of Results"),
  ...table(["Measure", "Result"], [
    ["Test accuracy (ResNet-18)", pct(cnn.accuracy)], ["Macro F1-score (ResNet-18)", cnn.macro_f1.toFixed(3)],
    ["Best validation accuracy", pct(R.best_val)], ["Test accuracy (Random Forest baseline)", pct(rf.accuracy)],
    ["Test images", "450 (150 per class)"], ["Calibration temperature (T)", R.temperature.toFixed(2)],
  ], [5000, 3800], "Summary of results", { center: true }),
  H2("5.2 Accuracy and Loss Curves"),
  P(`The graphs below show how accuracy and loss changed over the ${R.epochs} training epochs. In the early epochs the learning rate is high, so validation accuracy jumps up and down. As the learning rate decreases, both curves rise steadily and meet at about 97%. Training and validation accuracy stay close together, which shows the model is not simply memorising the training images (no major overfitting).`),
  ...img("accuracy_curve.png", 450, "Training vs validation accuracy"),
  ...img("loss_curve.png", 450, "Training vs validation loss"),
  H2("5.3 Confusion Matrix"),
  P("The confusion matrix shows, for each true class (rows), how many test images were predicted as each class (columns). The diagonal holds the correct predictions."),
  ...img("confusion_matrix.png", 380, "Confusion matrix of ResNet-18 on the test set (450 images)"),
  P(`All 150 healthy leaves were identified correctly. Most mistakes are between Blight and Leaf Spot (${R.cm[0][2]} blight leaves predicted as leaf spot and ${R.cm[2][0]} leaf-spot leaves predicted as blight), because both diseases produce brown spots that look similar.`),
  H2("5.4 Classification Report"),
  ...table(["Class", "Precision", "Recall", "F1-Score", "Test Images"],
    [...R.classes.map(c => [R.pretty[c], cnn.report[c].precision.toFixed(3), cnn.report[c].recall.toFixed(3), cnn.report[c]["f1-score"].toFixed(3), String(cnn.report[c].support)]),
      ["Overall accuracy", "", "", pct(cnn.accuracy), "450"]],
    [2400, 1600, 1600, 1600, 1600], "ResNet-18 classification report (test set)", { center: true }),
  LP("Precision", "Out of all leaves predicted as a class, how many really belonged to it."),
  LP("Recall", "Out of all leaves of a class, how many the model found."),
  LP("F1-score", "The balance (harmonic mean) of precision and recall."),
  H2("5.5 Model Comparison"),
  ...table(["Model", "Accuracy", "Macro F1", "Features"], [
    ["Colour Histogram + Random Forest", pct(rf.accuracy), rf.macro_f1.toFixed(3), "48 hand-made colour features"],
    ["ResNet-18 CNN", pct(cnn.accuracy), cnn.macro_f1.toFixed(3), "Learned automatically from pixels"],
  ], [3400, 1500, 1500, 2400], "Baseline vs deep learning model", { center: true }),
  ...img("model_comparison.png", 420, "Model comparison: Random Forest vs ResNet-18"),
  P(`The CNN performs ${((cnn.accuracy - rf.accuracy) * 100).toFixed(1)} percentage points better than the baseline. Colour alone cannot separate diseases that have similar colours; the CNN also learns the shape and texture of the spots.`),
  H2("5.6 Explainability with Grad-CAM"),
  P("Grad-CAM (Gradient-weighted Class Activation Mapping) creates a heatmap that shows which part of the image the model looked at to make its decision. Red/yellow areas had the most influence."),
  ...img("gradcam.png", 540, "Grad-CAM heatmaps (top: original leaf, bottom: heatmap)"),
  P("In some examples (such as the second blight leaf) the model focuses on the brown diseased patches. In others it looks at the leaf edges or even the background. This tells us that the model has partly learned shortcuts from the plain PlantVillage background, which is a known weakness of lab datasets. Grad-CAM helped us find this problem, and fixing it is part of our future work."),
  H2("5.7 Confidence Calibration"),
  P(`The raw confidence of a neural network is not always reliable. We use temperature scaling (Guo et al., 2017): the model’s output scores are divided by a single number T learned on the validation set. For our model T = ${R.temperature.toFixed(2)} (a value below 1 means the model was slightly under-confident, so calibration makes it a little more confident). After calibration, the confidence shown to the farmer better matches how often the model is actually right. If confidence is below 60%, the app shows a warning.`),
  H2("5.8 Web Application Output"),
  P("The screenshots below show the working web application. A tomato leaf with early blight was uploaded; the app predicted Blight, showed the confidence for each class, the Grad-CAM heatmap, and the precautions and measures for tomato blight."),
  ...img("app_upload.png", 440, "Web application – upload screen"),
  ...img("app_result.png", 370, "Web application – prediction result with advice"),
  H2("5.9 Discussion of Results"),
  P("The results show that the ResNet-18 model learns the visual signs of leaf diseases well and clearly outperforms the colour-only baseline. Compared with the basic CNN approach used in many earlier student projects, our system adds several improvements:"),
  ...table(["Aspect", "Basic CNN Approach", "Our Project"], [
    ["Model", "2 Conv layers + Flatten + Dense(256)", "ResNet-18 with residual connections"],
    ["Parameters", "≈ 47.8 million (mostly one dense layer)", `≈ ${R.params_m} million (about 4× smaller)`],
    ["Baseline comparison", "None", "Colour histogram + Random Forest"],
    ["Data split", "Train / validation only", "Train / validation / separate test set"],
    ["Augmentation", "Not used", "Flip, rotation, brightness/contrast"],
    ["Evaluation", "Accuracy only", "Precision, recall, F1, confusion matrix"],
    ["Explainability", "None", "Grad-CAM heatmaps"],
    ["Confidence", "Raw softmax", "Temperature-calibrated + low-confidence warning"],
    ["Input checking", "None", "Blur, brightness, leaf/non-leaf check"],
    ["Deployment", "Notebook only", "Flask web app with bilingual advice"],
  ], [2300, 3200, 3300], "Basic CNN approach vs our project"),
  P("At the same time, the results have some limitations:"),
  bullet("Deep learning is slow without a GPU. We trained on a CPU, so we used smaller images and a moderate number of epochs.", "Limited computing power"),
  bullet("PlantVillage photos have a plain background. Real field photos have soil, other leaves and shadows, so accuracy in the field may be lower.", "Lab images vs field images"),
  bullet("The model only knows three classes. A leaf with a different disease (for example, a virus) will be forced into one of these three.", "Limited classes"),
  bullet("Grad-CAM showed that the model sometimes looks at the leaf edges or background instead of the disease spots.", "Background shortcuts"),
  bullet("The advice given is general. Farmers should confirm chemical treatments with a local agriculture officer or KVK.", "General advice only"),
);
// ---- Chapter 6
B.push(CH("CONCLUSION"));
B.push(H2("6.1 Conclusion"),
  P(`In this project we built a complete plant disease detection system using machine learning. Using ${R.total_images.toLocaleString("en-IN")} images from the PlantVillage dataset, we trained a ResNet-18 CNN that classifies tomato and potato leaves as Healthy, Blight or Leaf Spot with ${pct(cnn.accuracy)} accuracy on unseen test images, compared with ${pct(rf.accuracy)} for a colour-histogram Random Forest baseline.`),
  P("Beyond the model, we built a working web application that checks image quality, gives a calibrated confidence score, highlights the infected area using Grad-CAM, and suggests crop-specific precautions in English and Hindi. This makes the system practical and understandable for farmers."),
  P("The project shows that machine learning can be a low-cost and effective tool for early disease detection. With more field images, more crops and an offline mobile app, it can be developed into a useful tool for Indian farmers."),
  H2("6.2 Future Scope"),
  bullet("Add more crops (wheat, rice, sugarcane, maize) and more diseases.", "More crops and diseases"),
  bullet("Collect real photos from fields around Pantnagar to make the model work better outside the lab.", "Field data"),
  bullet("Convert the model to TensorFlow Lite / ONNX so it runs offline on a mobile phone.", "Offline mobile app"),
  bullet("Fine-tune ImageNet-pretrained weights on a GPU, and try lighter, more accurate models such as MobileNet or EfficientNet.", "Better models"),
  bullet("Show disease severity (how much of the leaf is affected), not just the class.", "Severity estimation"),
  bullet("Combine with weather data to warn farmers before an outbreak.", "Weather-based alerts"),
  bullet("Add more Indian languages and voice output for farmers who cannot read.", "More languages and voice"),
);
// ---- References
B.push(H1("REFERENCES"));
[
  "Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.",
  "Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419",
  "Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. Computers and Electronics in Agriculture, 145, 311–318. https://doi.org/10.1016/j.compag.2018.01.009",
  "Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). A comparative study of fine-tuning deep learning models for plant disease identification. Computers and Electronics in Agriculture, 161, 272–279.",
  "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778.",
  "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. Proceedings of the IEEE International Conference on Computer Vision (ICCV), 618–626.",
  "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning (ICML), 1321–1330.",
  "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
  "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), 436–444. https://doi.org/10.1038/nature14539",
  "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR).",
  "Savary, S., Willocquet, L., Pethybridge, S. J., Esker, P., McRoberts, N., & Nelson, A. (2019). The global burden of pathogens and pests on major food crops. Nature Ecology & Evolution, 3, 430–439.",
  "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems (NeurIPS), 32.",
].forEach(r => B.push(numbered(r, "refs")));

// ---- Appendix A: Source code
B.push(H1("SOURCE CODE", { appendix: "A" }));
B.push(P("The complete source code of the project is available on GitHub:"),
  P(t("https://github.com/Nihaar12/plant-disease-ml", { bold: true })),
  H3("How to Run"),
  ...code(["pip install torch torchvision pillow scikit-learn matplotlib flask",
    "python -m src.build_dataset <PlantVillage raw/color folder>   # pick 1,000 images per class",
    "python -m src.prepare_data      # split data into train/val/test",
    "python -m src.train_cnn         # train ResNet-18",
    "python -m src.train_baseline    # Random Forest baseline",
    "python -m src.evaluate          # metrics + confusion matrix",
    "python app.py                   # start the web app at http://127.0.0.1:5000"].join("\n")),
);
const REPO = path.join(__dirname, "..");
const UPD = REPO;
const src = (f) => fs.existsSync(path.join(UPD, f)) ? path.join(UPD, f) : path.join(REPO, f);
[["src/config.py", "Project Settings"], ["src/build_dataset.py", "Building the Dataset"], ["src/preprocessing.py", "Image Preprocessing"], ["src/model.py", "ResNet-18 Model"],
  ["src/prepare_data.py", "Data Splitting"], ["src/train_cnn.py", "Training ResNet-18"],
  ["src/train_baseline.py", "Baseline: Colour Histogram + Random Forest"], ["src/evaluate.py", "Evaluation"],
  ["src/quality_guard.py", "Image Quality Guard"], ["src/calibration.py", "Confidence Calibration"], ["src/gradcam.py", "Grad-CAM"],
  ["src/predictor.py", "Prediction Pipeline"], ["src/predict.py", "Single-Image Prediction (Command Line)"]]
  .forEach(([f, title]) => { B.push(H3(`${title} (${f})`)); B.push(...code(fs.readFileSync(src(f), "utf8").trimEnd())); });
B.push(H3("Web Application (app.py)"));
B.push(...code(fs.readFileSync(src("app.py"), "utf8").trimEnd()));
B.push(H3("Farmer Advice (src/advice.py, excerpt)"));
{
  const adv = fs.readFileSync(src("src/advice.py"), "utf8");
  B.push(...code("# ... advice tables TREATMENT_GUIDE, CROP_OVERRIDES, HINDI_OVERRIDES (text only) ...\n\n"
    + adv.slice(adv.indexOf("def get_advice")).trimEnd()));
}

// ---- Appendix B: Abstract in Hindi
B.push(H1("ABSTRACT IN HINDI", { appendix: "B" }));
B.push(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [hi("सारांश", { size: 32, bold: true })] }),
  ...[
    "पौधों के रोग हर वर्ष किसानों को भारी नुकसान पहुँचाते हैं। भारत में अधिकांश किसान पत्तियों को देखकर स्वयं या किसी विशेषज्ञ से पूछकर रोग की पहचान करते हैं, जिसमें समय लगता है और गाँवों में विशेषज्ञ आसानी से उपलब्ध नहीं होते। जब तक रोग की पहचान होती है, तब तक वह प्रायः खेत के बड़े हिस्से में फैल चुका होता है।",
    `इस परियोजना में हमने एक पादप रोग पहचान प्रणाली (Plant Disease Detection System) बनाई है, जो पत्ती की एक फोटो लेकर बताती है कि पत्ती स्वस्थ (Healthy) है या उसमें झुलसा (Blight) या पत्ती धब्बा (Leaf Spot) रोग है। इसके लिए हमने सार्वजनिक PlantVillage डेटासेट से टमाटर और आलू की ${R.total_images.toLocaleString("en-IN")} पत्तियों की तस्वीरों का उपयोग किया। हमने दो तरीकों की तुलना की: (1) रंग हिस्टोग्राम और रैंडम फ़ॉरेस्ट (Random Forest) पर आधारित एक सरल मशीन लर्निंग मॉडल, और (2) ResNet-18 नामक एक डीप लर्निंग मॉडल, जो एक कन्वोल्यूशनल न्यूरल नेटवर्क (CNN) है।`,
    `परीक्षण (test) डेटा पर ResNet-18 मॉडल ने ${pct(cnn.accuracy)} सटीकता (accuracy) प्राप्त की, जबकि रैंडम फ़ॉरेस्ट मॉडल की सटीकता ${pct(rf.accuracy)} रही।`,
    "प्रशिक्षित मॉडल को एक सरल Flask वेब एप्लिकेशन में जोड़ा गया है। उपयोगकर्ता फ़सल चुनकर पत्ती की फोटो अपलोड करता है और उसे रोग का नाम, विश्वास स्तर (confidence), संक्रमित भाग को दिखाने वाला Grad-CAM हीटमैप, तथा अंग्रेज़ी और हिंदी में सावधानियाँ और उपचार के उपाय मिलते हैं। ऐप पहले फोटो की गुणवत्ता (धुंधलापन, रोशनी और क्या चित्र वास्तव में पत्ती का है) की जाँच करता है और मॉडल के आश्वस्त न होने पर उपयोगकर्ता को चेतावनी देता है।",
  ].map(x => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 200, line: 400, lineRule: "auto" }, children: [hi(x)] })),
  new Paragraph({ spacing: { after: 200, line: 400, lineRule: "auto" }, children: [hi("मुख्य शब्द: ", { bold: true }), hi("पादप रोग पहचान, मशीन लर्निंग, डीप लर्निंग, CNN, ResNet-18, रैंडम फ़ॉरेस्ट, Grad-CAM, Flask, PlantVillage।")] }),
);

// ---- Appendix C: Vitae
TEAM.forEach((m, i) => {
  B.push(H1("VITAE", { appendix: "C", noIndex: i > 0 }));
  const she = m.name === "Prachi Kumari";
  B.push(...blank(1),
    P([t("The author, "), t(m.name, { bold: true }), t(", was born on "), t("DD-MM-2003", { hl: true }), t(`. ${she ? "She" : "He"} passed ${she ? "her" : "his"} High School and Intermediate from `), t("[School Name, City]", { hl: true }), t(`. ${she ? "She" : "He"} joined as an undergraduate student in the College of Technology, Govind Ballabh Pant University of Agriculture & Technology, Pantnagar, for the programme Bachelor of Technology (Information Technology).`)]),
    ...blank(1),
    P(t("Address for Communication:", { bold: true }), { after: 80 }),
    P([t(m.name + " ("), t(m.id, { hl: true }), t(")")], { after: 40, align: AlignmentType.LEFT }),
    P(t("[Address line], [City]", { hl: true }), { after: 40, align: AlignmentType.LEFT }),
    P([t("Pin Code – "), t("XXXXXX", { hl: true })], { after: 40, align: AlignmentType.LEFT }),
    P([t("Mobile No. – "), t("(+91) XXXXXXXXXX", { hl: true })], { after: 40, align: AlignmentType.LEFT }),
    P([t("E-mail – "), t("name@example.com", { hl: true })], { after: 40, align: AlignmentType.LEFT }),
  );
});

// ---------- DOCUMENT ----------
const TEXT_W = 11906 - 2160 - 1440; // A4 width minus binding-side and right margins
const SMALL = new Set(["of", "the", "and", "with", "vs", "a", "an", "to", "for", "in", "on"]);
const titleCase = (s) => s.toLowerCase().split(" ").map((w, i) =>
  /^(ml|cnn|ii)$/.test(w) ? w.toUpperCase() : (i > 0 && SMALL.has(w) ? w : w.replace(/^[(]?[a-z]/, c => c.toUpperCase()))).join(" ");
const mkHeader = (title) => new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  children: title ? [t(title, { size: 20, italics: true })] : [] })] });
const mkFooter = (withNum) => new Footer({ children: [new Paragraph({
  alignment: AlignmentType.RIGHT,
  border: { top: { style: BorderStyle.SINGLE, size: 6, color: "000000", space: 4 } },
  children: [t("DEPARTMENT OF INFORMATION TECHNOLOGY, COLLEGE OF TECHNOLOGY, PANTNAGAR", { size: 17 }),
    ...(withNum ? [t("   |   ", { size: 17 }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20, bold: true })] : [])],
})] });

// ---- index / lists (built after the body so they can list every section) ----
const pg = (text) => (PAGES[text] ? String(PAGES[text]) : "–");
const leaderLine = (runs, o = {}) => new Paragraph({
  tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: "dot" }],
  indent: o.indent, spacing: { before: o.before || 0, after: o.after ?? 40, line: 276, lineRule: "auto" }, keepNext: o.keepNext,
  children: runs,
});
const colHead = (a, b) => new Paragraph({
  tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W }],
  border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "000000", space: 2 } }, spacing: { after: 160 },
  children: [t(a, { bold: true, size: 22 }), t("\t" + b, { bold: true, size: 22 })],
});
const INDEX = [H1("TABLE OF CONTENTS", { noIndex: true }), colHead("CONTENTS", "PAGE NO.")];
const FRONT_TOC = ["ACKNOWLEDGEMENT", "ABSTRACT", "LIST OF FIGURES", "LIST OF TABLES", "ABBREVIATIONS"];
FRONT_TOC.forEach(x => INDEX.push(leaderLine([t(x, { size: 22 }), t("\t" + pg(x), { size: 22 })], { after: 60 })));
INDEX.push(new Paragraph({ spacing: { after: 60 }, children: [t("")] }));
OUTLINE.forEach((e, i) => {
  if (e.front) return;
  if (e.type === "h1") {
    const tc = titleCase(e.text);
    const label = e.num ? `Chapter ${e.num}: ${tc}` : (e.appendix ? `Appendix ${e.appendix}: ${tc}` : tc);
    INDEX.push(leaderLine([t(label, { bold: true, size: 23 }), t("\t" + pg(e.text), { bold: true, size: 23 })],
      { before: 140, keepNext: OUTLINE[i + 1] && OUTLINE[i + 1].type === "h2" }));
  } else if (e.type === "h2") {
    INDEX.push(leaderLine([t(e.text, { size: 22 }), t("\t" + pg(e.text), { size: 22 })], { indent: { left: 567 } }));
  }
});
const LOF = [H1("LIST OF FIGURES", { noIndex: true, front: true }), colHead("FIGURE", "PAGE NO.")];
const LOT = [H1("LIST OF TABLES", { noIndex: true, front: true }), colHead("TABLE", "PAGE NO.")];
OUTLINE.filter(e => e.type === "fig").forEach(e => LOF.push(leaderLine([t(e.text, { size: 22 }), t("\t" + pg(e.text), { size: 22 })], { after: 100 })));
OUTLINE.filter(e => e.type === "tab").forEach(e => LOT.push(leaderLine([t(e.text, { size: 22 }), t("\t" + pg(e.text), { size: 22 })], { after: 100 })));
fs.writeFileSync(path.join(__dirname, "outline.json"), JSON.stringify([...FRONT_TOC.map(text => ({ type: "h1", text })), ...OUTLINE.filter(e => !e.front)], null, 1));

// split a list of blocks into sections at each H1 marker
function toSections(items, group) {
  const out = []; let cur = { title: "", group, children: [] };
  for (const it of items) {
    if (it && it.__h1 !== undefined) { if (cur.children.length) out.push(cur); cur = { title: it.__h1, group, children: [it.p] }; }
    else cur.children.push(it);
  }
  if (cur.children.length) out.push(cur);
  return out;
}
const SECTIONS = [...toSections(front, "none"), ...toSections(INDEX, "none"),
  ...toSections(ACKS, "roman"), ...toSections(ABS, "roman"), ...toSections(LOF, "roman"), ...toSections(LOT, "roman"), ...toSections(ABBR, "roman"),
  ...toSections(B, "arabic")];
let lastGroup = null;
SECTIONS.forEach(sec => { sec.restart = sec.group !== lastGroup && sec.group !== "none"; lastGroup = sec.group; });
const numCfg = (ref, fmt, txt) => ({ reference: ref, levels: [{ level: 0, format: fmt, text: txt, alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] });

const doc = new Document({
  creator: "Group " + GROUP, title: "Plant Disease Detection Using Machine Learning",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: GREEN },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 120, after: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true },
        paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    numCfg("bullets", LevelFormat.BULLET, "•"), numCfg("nums", LevelFormat.DECIMAL, "%1."),
    numCfg("steps", LevelFormat.DECIMAL, "%1."), numCfg("refs", LevelFormat.DECIMAL, "[%1]"),
  ] },
  sections: SECTIONS.map((sec) => ({
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1440, bottom: 1440, left: 2160, right: 1440, header: 708, footer: 708 },
      pageNumbers: sec.group === "roman" ? { ...(sec.restart ? { start: 1 } : {}), formatType: NumberFormat.LOWER_ROMAN }
        : sec.group === "arabic" ? { ...(sec.restart ? { start: 1 } : {}), formatType: NumberFormat.DECIMAL } : undefined } },
    headers: { default: mkHeader(sec.title) },
    footers: { default: mkFooter(sec.group !== "none") },
    children: sec.children,
  })),
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[2] || "report.docx", b); console.log("ok"); });
