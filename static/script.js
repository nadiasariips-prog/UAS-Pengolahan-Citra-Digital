const operations = {
  warna: [
    ["gray","RGB ke Grayscale"],["binary","RGB ke Biner (Thresholding)"],["hsv","RGB ke HSV"],["ycbcr","RGB ke YCbCr"]
  ],
  piksel: [
    ["add","Penjumlahan (butuh gambar kedua)"],["subtract","Pengurangan (butuh gambar kedua)"],
    ["multiply","Perkalian (butuh gambar kedua)"],["divide","Pembagian (butuh gambar kedua)"],
    ["and","AND (butuh gambar kedua)"],["or","OR (butuh gambar kedua)"],["not","NOT"],
    ["xor","XOR (butuh gambar kedua)"],["brightness","Brightness"],["contrast","Contrast"],
    ["negative","Image Negative"],["global","Global Thresholding"],["adaptive","Adaptive Thresholding"]
  ],
  histogram: [
    ["gray_hist","Histogram Grayscale"],["rgb_hist","Histogram RGB"],["normalized","Histogram Normalisasi"],
    ["matching","Histogram Matching (butuh gambar referensi)"],["stretch","Histogram Stretching"]
  ],
  geometri: [
    ["translate","Translasi"],["rotate","Rotasi"],["scale","Scaling"],["flip_h","Flipping Horizontal"],["flip_v","Flipping Vertikal"]
  ],
  pemulihan: [["restore","Salt-and-Pepper Noise + Median Filter"]]
};
const category = document.getElementById("category");
const operation = document.getElementById("operation");
const parameters = document.getElementById("parameters");
function addParam(label,name,value,type="number",step="1",min=null,max=null){
  const wrap=document.createElement("label"); wrap.className="param"; wrap.textContent=label;
  const input=document.createElement("input"); input.type=type; input.name=name; input.value=value;
  if(type==="number"){input.step=step;if(min!==null)input.min=min;if(max!==null)input.max=max;}
  wrap.appendChild(input);parameters.appendChild(wrap);
}
function update(){
  operation.innerHTML="";
  (operations[category.value]||[]).forEach(([value,label])=>{const o=document.createElement("option");o.value=value;o.textContent=label;operation.appendChild(o);});
  updateParams();
}
function updateParams(){
  parameters.innerHTML="";
  const c=category.value,o=operation.value;
  if((c==="warna"&&o==="binary")||o==="global") addParam("Ambang (0–255)","threshold",127,"number","1",0,255);
  if(o==="brightness") addParam("Nilai brightness (-100 sampai 100)","value",30,"number","1",-100,100);
  if(o==="contrast") addParam("Faktor contrast (contoh 1.5)","alpha",1.5,"number","0.1",0.1,3);
  if(o==="adaptive") addParam("Ukuran blok (bilangan ganjil)","block",11,"number","2",3,99);
  if(o==="translate"){addParam("Geser horizontal (piksel)","tx",50);addParam("Geser vertikal (piksel)","ty",30);}
  if(o==="rotate") addParam("Sudut rotasi (derajat)","angle",45,"number","1",-360,360);
  if(o==="scale") addParam("Faktor skala","scale",1.5,"number","0.1",0.1,3);
  if(c==="pemulihan"){addParam("Tingkat noise (0.01–0.5)","amount",0.05,"number","0.01",0.001,0.5);const wrap=document.createElement("label");wrap.className="param";wrap.textContent="Kernel Median Filter";const sel=document.createElement("select");sel.name="kernel";[3,5,7].forEach(n=>{const opt=document.createElement("option");opt.value=n;opt.textContent=n+" × "+n;sel.appendChild(opt)});wrap.appendChild(sel);parameters.appendChild(wrap);}
}
category.addEventListener("change",update);operation.addEventListener("change",updateParams);update();
