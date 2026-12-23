"use strict";

// Convert model tables to numeric series without inventing missing values.
const ChartPlots = (() => {
    const colors = ["#146ba2","#c14b33","#25814e","#7853ad","#c18b20","#008b91","#875749","#55657b"];
    const clean = value => String(value ?? "").trim();
    function number(value) {
        let text = clean(value).replaceAll("−","-").replace(/\s+/g,"");
        if (/^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$/.test(text)) text=text.replaceAll(",","");
        if (/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?%?$/i.test(text)) {
            const n=Number(text.replace(/%$/,""));return Number.isFinite(n)?n:null;
        }
        // The exam's intensity plots express their coordinates relative to L.
        if (/^L(?:\/L|-1)?$/i.test(text)) return 1;
        const fraction=text.match(/^(\d+(?:\.\d+)?)?L\/(\d+(?:\.\d+)?)$/i);
        if(fraction && Number(fraction[2])!==0)return Number(fraction[1]||1)/Number(fraction[2]);
        return null;
    }
    function csvLine(line) {
        const cells=[];let value="",quoted=false;
        for(let i=0;i<line.length;i++){
            const c=line[i];
            if(c==='"'){
                if(quoted&&line[i+1]==='"'){value+='"';i++;}
                else quoted=!quoted;
            }else if(c===","&&!quoted){cells.push(value.trim());value="";}
            else value+=c;
        }
        cells.push(value.trim());return cells;
    }
    function tables(output) {
        if(output.csv_tables?.length)return output.csv_tables.map(t=>t.rows);
        const text=output.display_text||output.text||"";
        if(text.includes("|")){
            const lines=text.split(/\r?\n/).filter(v=>v.includes("|")&&!/^\s*\|?[\s|:-]+\|?\s*$/.test(v)&&!(output.model==="deplot"&&/^\s*(?:chart )?title\s*\|/i.test(v)));
            const outer=lines.every(v=>v.trim().startsWith("|")&&v.trim().endsWith("|"));
            return [lines.map(v=>{
                const cells=v.split("|").map(clean);
                return outer?cells.slice(1,-1):cells;
            })];
        }
        if(text.includes(",")){
            const fenced=[...text.matchAll(/```(?:csv)?\s*\n([\s\S]*?)```/gi)].map(m=>m[1]);
            return (fenced.length?fenced:[text]).map(block=>block.trim().split(/\r?\n/)
                .filter(v=>v.includes(",")&&!v.trim().startsWith("#")&&!v.trim().startsWith("```")).map(csvLine));
        }
        return [];
    }
    function range(value){
        const m=clean(value).match(/^([+-]?\d+(?:\.\d+)?)\s*[-–]\s*([+-]?\d+(?:\.\d+)?)$/);
        return m?[Number(m[1]),Number(m[2])]:null;
    }
    function parseTable(rows){
        if(rows.length<2||rows[0].length<2)return null;
        const headers=rows[0].map(clean),body=rows.slice(1);
        const labels=headers.map(x=>x.toLowerCase());
        const symbolic=body.some(row=>row.some(v=>/^(?:\d*L(?:\/\d+|\/L|-\s*1)?|L)\s*$/i.test(clean(v))));
        const preview={series:[],symbolic,intervals:false,grid:false,xLabel:headers[0],yLabel:headers[1],limits:[]};
        // Binary occupancy grids are encoded with y-axis row labels, x-axis
        // column labels, and explicit checkmarks or ones in occupied cells.
        if(headers.length>=4&&!headers[0]&&headers.slice(1).every(v=>number(v)!==null)
            &&body.every(r=>number(r[0])!==null)&&body.flatMap(r=>r.slice(1)).every(v=>/^(?:|0|1|☑|✓|✔|■|●|x|X|×)$/.test(clean(v)))){
            const points=[];
            for(const row of body)for(let j=1;j<headers.length;j++){
                if(/^(?:1|☑|✓|✔|■|●|x|X|×)$/.test(clean(row[j])))points.push({x:number(headers[j]),y:number(row[0])});
            }
            preview.grid=true;preview.xLabel="X";preview.yLabel="Y";
            preview.limits=[{x:number(headers[1]),y:Math.min(...body.map(r=>number(r[0])))},
                            {x:number(headers.at(-1)),y:Math.max(...body.map(r=>number(r[0])))}];
            preview.series.push({name:"Occupied cells",points,scatter:true});
            return preview;
        }
        const labelIndex=labels.findIndex(v=>/^(?:point|label|name|marker|id)$/.test(v));
        const xIndices=labels.map((v,i)=>/^x(?:[_\s]?\d+)?(?:\s*\(.*\))?$/.test(v)?i:-1).filter(i=>i>=0);
        const pairs=xIndices.length>1&&xIndices.every(i=>/^y(?:[_\s]?\d+)?(?:\s*\(.*\))?$/.test(labels[i+1]||""));
        const xIndex=xIndices[0]??(labelIndex===0?1:0);
        preview.xLabel=headers[xIndex]||"X";
        const mappings=pairs?xIndices.map(i=>[i,i+1]):headers.map((_,i)=>[xIndex,i]).filter(([,i])=>i!==xIndex&&i!==labelIndex);
        for(const [x,y] of mappings){
            const points=[];
            const xs=new Set();let repeated=false;
            for(const row of body){
                const xValue=number(row[x]),yValue=number(row[y]);
                const interval=xValue===null?range(row[x]):null;
                if(interval){
                    preview.intervals=true;
                    points.push({x:interval[0],y:yValue},{x:interval[1],y:yValue});continue;
                }
                if(xValue===null)continue;
                if(xs.has(xValue)&&yValue!==null)repeated=true;
                xs.add(xValue);
                points.push({x:xValue,y:yValue,label:labelIndex>=0?clean(row[labelIndex]):""});
            }
            if(points.some(p=>p.y!==null)){
                preview.series.push({name:headers[y]||"Value "+(y+1),points,scatter:labelIndex===0||labels[labelIndex]==="point"||repeated});
            }
        }
        if(preview.series.length>1)preview.yLabel="Value";
        else if(preview.series.length===1)preview.yLabel=preview.series[0].name;
        return preview.series.length?preview:null;
    }
    function previews(output){
        if(output.model==="lineex"&&Array.isArray(output.plot_series)){
            const series=output.plot_series.map(s=>({name:clean(s.name),scatter:!!s.scatter,
                points:(s.points||[]).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y))})).filter(s=>s.points.length);
            return series.length?[{series,limits:[],symbolic:false,intervals:false,grid:false,
                xLabel:output.plot_x_label||"X",yLabel:output.plot_y_label||"Y",coordinate_space:output.coordinate_space||"data"}]:[];
        }
        return tables(output).map(parseTable).filter(Boolean);
    }
    function limits(previewsByModel){
        const points=previewsByModel.flat().flatMap(p=>[...p.limits,...p.series.flatMap(s=>s.points)]);
        function domain(values){
            const valid=values.filter(v=>v!==null&&Number.isFinite(v));
            if(!valid.length)return [0,1];
            let low=Math.min(...valid),high=Math.max(...valid);
            if(low===high){const pad=Math.max(0.5,Math.abs(low)*0.15);low-=pad;high+=pad;}
            return [low,high];
        }
        return {x:domain(points.map(p=>p.x)),y:domain(points.map(p=>p.y))};
    }
    function svgPlot(preview,domain){
        const wrap=document.createElement("div");wrap.className="chart-preview";
        const W=360,H=247,L=47,R=12,T=12,B=40,w=W-L-R,h=H-T-B;
        const ns="http://www.w3.org/2000/svg";
        function node(tag,attrs={},text){
            const el=document.createElementNS(ns,tag);
            for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
            if(text!==undefined)el.textContent=text;
            return el;
        }
        const svg=node("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Reconstructed chart from recognized data"});
        const px=x=>L+(x-domain.x[0])/(domain.x[1]-domain.x[0])*w;
        const py=y=>T+h-(y-domain.y[0])/(domain.y[1]-domain.y[0])*h;
        const format=v=>String(Number(v.toPrecision(4)));
        const normalized=preview.symbolic;
        const label=(v,x,y,attrs={})=>node("text",{x,y,fill:"#536671","font-size":10,...attrs},v);
        for(let i=0;i<=4;i++){
            const x=domain.x[0]+(domain.x[1]-domain.x[0])*i/4;
            const y=domain.y[0]+(domain.y[1]-domain.y[0])*i/4;
            svg.append(node("line",{x1:px(x),x2:px(x),y1:T,y2:T+h,stroke:"#e1e8ec"}));
            svg.append(node("line",{x1:L,x2:L+w,y1:py(y),y2:py(y),stroke:"#e1e8ec"}));
            svg.append(label(format(x),px(x),T+h+14,{"text-anchor":"middle"}));
            svg.append(label(format(y),L-6,py(y)+3,{"text-anchor":"end"}));
        }
        svg.append(node("path",{d:`M${L} ${T}V${T+h}H${L+w}`,stroke:"#667b85",fill:"none"}));
        const axisLabel=s=>s.length>29?s.slice(0,27)+"…":s;
        svg.append(label(axisLabel(preview.xLabel||"X"),L+w/2,H-5,{"text-anchor":"middle"}));
        svg.append(label(axisLabel(preview.yLabel||"Y"),12,T+h/2,{"text-anchor":"middle",transform:`rotate(-90 12 ${T+h/2})`}));
        preview.series.forEach((series,i)=>{
            const color=colors[i%colors.length];let path="",previous=false;
            for(const p of series.points){
                if(p.y===null){previous=false;continue;}
                const x=px(p.x),y=py(p.y);
                if(!series.scatter)path+=(previous?" L":" M")+x+" "+y;
                previous=true;
            }
            if(path)svg.append(node("path",{d:path,stroke:color,"stroke-width":1.9,fill:"none","stroke-linejoin":"round"}));
            for(const p of series.points){
                if(p.y===null)continue;
                const x=px(p.x),y=py(p.y);
                const point=preview.grid?node("rect",{x:x-3,y:y-3,width:6,height:6,fill:color})
                    :node("circle",{cx:x,cy:y,r:series.scatter?3.3:2.7,fill:color});
                point.append(node("title",{},`${series.name}: (${format(p.x)}, ${format(p.y)})${p.label?" · "+p.label:""}`));
                svg.append(point);
                if(p.label&&series.scatter)svg.append(label(p.label,x+4,y-5,{"font-size":9,fill:color}));
            }
        });
        wrap.append(svg);
        if(preview.series.length>1){
            const legend=document.createElement("div");legend.className="chart-plot-legend";
            preview.series.forEach((series,i)=>{
                const item=document.createElement("span"),swatch=document.createElement("i");
                swatch.style.backgroundColor=colors[i%colors.length];item.append(swatch,document.createTextNode(series.name));legend.append(item);
            });wrap.append(legend);
        }
        if(normalized||preview.intervals){
            const note=document.createElement("p");note.className="chart-plot-note";
            note.textContent=[normalized?"Symbolic L-axis normalized to 1 (L−1 shown at the endpoint).":"",preview.intervals?"Ranges shown as horizontal segments when a numeric value is available.":""].filter(Boolean).join(" ");
            wrap.append(note);
        }
        return wrap;
    }
    return {previews,limits,svgPlot};
})();
if(typeof module!=="undefined")module.exports=ChartPlots;
