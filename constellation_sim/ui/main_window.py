#!/usr/bin/env python3
"""Qt desktop constellation simulator with an embedded Cesium 2D/3D view."""

from __future__ import annotations

import json
import csv
import io
import math
import heapq
import sys
import tempfile
import threading
import time
import os
import shutil
import hashlib
import sqlite3
import marshal
import zlib
import gc
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict, deque
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from constellation_sim.ui.rain_forecast_widget import RainForecastWidget

import ephem

try:
    from PySide6.QtCore import QCoreApplication, QDateTime, QEasingCurve, QEvent, QObject, QPropertyAnimation, QSettings, QThread, QTimer, QUrl, Qt, Signal, Slot
    from PySide6.QtGui import QAction, QBrush, QColor, QFont, QIcon, QPalette, QPainter, QPen, QPixmap
    from PySide6.QtWidgets import (
        QButtonGroup, QCheckBox, QComboBox, QDateTimeEdit, QDoubleSpinBox, QFileDialog,
        QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
        QMessageBox, QPushButton, QProgressBar, QScrollArea, QSlider, QSpinBox, QSplitter,
        QStackedWidget, QStyle, QTableWidget, QTableWidgetItem, QTabBar, QTabWidget,
        QToolBar, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget, QSizePolicy,
        QHeaderView,
    )
except ImportError as exc:
    raise SystemExit("缺少 PySide6。请在启动软件的 Python 环境执行：python -m pip install --upgrade -r requirements.txt") from exc

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWebEngineCore import QWebEngineSettings
    from PySide6.QtWebChannel import QWebChannel
except ImportError as exc:
    raise SystemExit(
        "PySide6已安装，但Qt WebEngine运行库缺失或DLL版本不一致。\n"
        "请在独立的 Python 环境执行：python -m pip install --upgrade -r requirements.txt"
    ) from exc


MODULE_FILE = Path(__file__).resolve()
PROJECT_ROOT = MODULE_FILE.parents[2]
ROOT = next((root for root in (PROJECT_ROOT, MODULE_FILE.parents[3]) if (root / "satgenpy" / "satgen").is_dir()), PROJECT_ROOT)
WEB_FILE = Path(__file__).with_name("viewer.html")
DEFAULT_TRAFFIC_GRID = Path(__file__).with_name("worldpop_h3_res3.csv")
sys.path.insert(0, str(ROOT / "satgenpy"))
import satgen  # noqa: E402
from constellation_sim.algorithm.models import SimulationConfig
from constellation_sim.algorithm.result_store import ResultStore
from constellation_sim.ui.web_bridge import MapBridge
from constellation_sim.algorithm.traffic_model import TrafficCell, TrafficModel, TrafficModelConfig, calculate_visibility
from constellation_sim.algorithm.traffic_preprocess import load_cells_csv
from constellation_sim.algorithm.planning import SlowFastLoopPlanner, PlannerConfig, DEFAULT_MODCOD_TABLE, S2_AND_S2X_MODCOD_TABLE, load_modcod_table, _graph, link_state, _slant_distance_km, _station_pointing, _axis_slew_seconds, _hop_statistics
from constellation_sim.algorithm.rain_model import synthetic_rain_attenuation_db
from constellation_sim.algorithm.rain_model import forecast_rain_attenuation_db
from feeder_integration import create_calculation_pages, create_simulation_pages


EARTH_RADIUS_M = 6_378_135.0
EARTH_FLATTENING = 1.0 / 298.26
MU = 3.986004418e14
DIAGNOSTIC_LOG_LOCK = threading.Lock()


def file_content_hash(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_diagnostic(path, event, **fields):
    """Append one compact diagnostic event without involving the UI thread."""
    if not path:
        return
    record={"wall_time":datetime.now().astimezone().isoformat(),"event":event,**fields}
    try:
        with DIAGNOSTIC_LOG_LOCK:
            with Path(path).open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
    except OSError:
        pass


class CenteredTabWidget(QWidget):
    """Compact segmented navigation centered independently of page width."""
    currentChanged=Signal(int)

    def __init__(self,parent=None):
        super().__init__(parent);self._buttons=[];self._overlay_navigation=[];self._header=None
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0);self._root_layout=layout
        navigation=QWidget();navigation.setObjectName("centeredTabNavigation");self._navigation=navigation
        nav_layout=QHBoxLayout(navigation);nav_layout.setContentsMargins(8,2,0,2);nav_layout.setSpacing(0);self._nav_layout=nav_layout
        self._segments=QWidget();self._segments.setObjectName("segmentedTabGroup")
        self._segment_layout=QHBoxLayout(self._segments);self._segment_layout.setContentsMargins(0,0,0,0);self._segment_layout.setSpacing(0)
        nav_layout.addWidget(self._segments,0,Qt.AlignmentFlag.AlignLeft);nav_layout.addStretch(1)
        self._stack=QStackedWidget();self._group=QButtonGroup(self);self._group.setExclusive(True)
        layout.addWidget(navigation);layout.addWidget(self._stack,1)

    def addNavigationWidget(self,widget):
        widget.setParent(self);widget.show();widget.raise_();self._overlay_navigation.append(widget)
        QTimer.singleShot(0,self._position_overlay_navigation)

    def setHeaderWidget(self,widget):
        self._header=widget
        self._root_layout.insertWidget(0,widget)

    def _position_overlay_navigation(self):
        # A hidden navigation widget can retain its old expanded geometry.
        # Using that stale height placed the planning switcher in the middle
        # of the map after the outer workspace tabs were removed.
        header_height=self._header.height() if self._header is not None and self._header.isVisible() else 0
        y=header_height+(self._navigation.height() if self._navigation.isVisible() else 0)+8
        for widget in self._overlay_navigation:
            if not widget.isVisible():continue
            size=widget.sizeHint();widget.resize(size);widget.move(max(0,(self.width()-widget.width())//2),y);widget.raise_()
            y+=widget.height()+4

    def resizeEvent(self,event):
        super().resizeEvent(event);self._position_overlay_navigation()
        overlay=getattr(self,"busy_overlay",None)
        if overlay is not None:overlay.setGeometry(self.rect())

    def setNavigationVisible(self,visible):self._navigation.setVisible(visible)

    def segmentWidget(self):return self._segments

    def addTab(self,widget,title):
        index=self._stack.addWidget(widget);button=QPushButton(title);button.setObjectName("segmentedTabButton");button.setCheckable(True)
        button.clicked.connect(lambda checked,i=index:self.setCurrentIndex(i));self._group.addButton(button,index)
        self._segment_layout.addWidget(button);self._buttons.append(button)
        if index==0:button.setChecked(True)
        return index

    def currentIndex(self):return self._stack.currentIndex()

    def setCurrentIndex(self,index):
        if not 0<=index<self._stack.count():return
        changed=index!=self._stack.currentIndex();self._stack.setCurrentIndex(index);self._buttons[index].setChecked(True)
        if changed:self.currentChanged.emit(index)


class SeekSlider(QSlider):
    """Timeline slider that can be dragged from any point on the groove."""
    def _set_from_pointer(self,event):
        ratio=max(0.0,min(1.0,float(event.position().x())/max(1,self.width()-1)))
        value=self.minimum()+round(ratio*(self.maximum()-self.minimum()))
        if value!=self.value():self.setValue(value)
        self.sliderMoved.emit(value)
    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            self.setSliderDown(True);self._set_from_pointer(event);event.accept();return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self.isSliderDown() and event.buttons()&Qt.MouseButton.LeftButton:
            self._set_from_pointer(event);event.accept();return
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.isSliderDown():
            self._set_from_pointer(event);self.setSliderDown(False);event.accept();return
        super().mouseReleaseEvent(event)


class BusyOverlay(QWidget):
    """Modal workspace progress indicator for long calculations."""
    def __init__(self,parent=None):
        super().__init__(parent);self._text="正在计算…";self._value=0;self._phase=0;self._started_at=None
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,False)
        self._timer=QTimer(self);self._timer.timeout.connect(self._tick);self.hide()
    def start(self,text):
        self._text=str(text);self._value=0;self._phase=0;self._started_at=time.perf_counter()
        if self.parentWidget() is not None:self.setGeometry(self.parentWidget().rect())
        self.show();self.raise_();self._timer.start(80);self.update()
    def set_progress(self,value,text=None):
        self._value=max(0,min(100,int(value)))
        if text:self._text=str(text)
        if not self.isVisible():self.start(self._text);self._value=max(0,min(100,int(value)))
        self.raise_();self.update()
    def stop(self):
        self._timer.stop();self.hide();self._started_at=None
    def _tick(self):self._phase=(self._phase+1)%12;self.update()
    def paintEvent(self,event):
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor(2,13,21,185))
        cx=self.width()//2;cy=self.height()//2;card_w=min(520,max(340,self.width()-80));card_h=174
        card=self.rect().adjusted(cx-card_w//2,cy-card_h//2,-(self.width()-cx-card_w//2),-(self.height()-cy-card_h//2))
        painter.setPen(QPen(QColor("#17647d"),1));painter.setBrush(QColor(7,31,45,245));painter.drawRoundedRect(card,10,10)
        painter.save();painter.translate(cx,cy-34);painter.rotate(self._phase*30)
        painter.setPen(QPen(QColor("#35e6ff"),5,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap));painter.drawArc(-22,-22,44,44,20*16,270*16);painter.restore()
        painter.setPen(QColor("#e7fbff"));font=painter.font();font.setPointSize(11);font.setBold(True);painter.setFont(font)
        painter.drawText(card.adjusted(22,78,-22,-52),Qt.AlignmentFlag.AlignHCenter|Qt.AlignmentFlag.AlignTop,self._text)
        elapsed=max(0,int(time.perf_counter()-self._started_at)) if self._started_at is not None else 0
        painter.setPen(QColor("#8dc7d8"));font.setPointSize(9);font.setBold(False);painter.setFont(font)
        painter.drawText(card.adjusted(22,112,-22,-18),Qt.AlignmentFlag.AlignHCenter|Qt.AlignmentFlag.AlignTop,f"进度 {self._value}%　已用时 {elapsed//60:02d}:{elapsed%60:02d}")
        painter.end()


class ResultTrendChart(QWidget):
    """One-unit time chart: delivered business or propagation delay."""
    def __init__(self,kind="business"):
        super().__init__();self.kind=kind;self.rows=[];self.hover_index=None
        self.setMinimumHeight(200);self.setMouseTracking(True)
    def append_values(self,time_s,*values):
        row=[]
        for value in (time_s,*values):
            try:number=float(value)
            except (TypeError,ValueError,OverflowError):number=float('nan') if self.kind in ('rain_rate','rain_rate_station','rain_fade','priority_delay') else 0.
            row.append(number if math.isfinite(number) or self.kind in ('rain_rate','rain_rate_station','rain_fade','priority_delay') else 0.)
        row=tuple(row)
        if self.rows and row[0]<self.rows[-1][0]:self.rows.clear()
        if self.rows and row[0]==self.rows[-1][0]:self.rows[-1]=row
        else:self.rows.append(row)
        self.rows=self.rows[-600:];self.update()
    def clear(self):self.rows.clear();self.hover_index=None;self.update()
    def mouseMoveEvent(self,event):
        if len(self.rows)<2:return
        left,right=64,24;w=max(1,self.width()-left-right);x=event.position().x()
        if not left<=x<=left+w:self.hover_index=None
        else:
            t0,t1=self.rows[0][0],self.rows[-1][0];target=t0+(x-left)/w*max(t1-t0,1e-9)
            self.hover_index=min(range(len(self.rows)),key=lambda i:abs(self.rows[i][0]-target))
        self.update()
    def leaveEvent(self,_event):self.hover_index=None;self.update()
    def paintEvent(self,_event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.fillRect(self.rect(),QColor("#071825"))
        left,right,top,bottom=64,24,40,34;w=max(1,self.width()-left-right);h=max(1,self.height()-top-bottom)
        p.setPen(QPen(QColor("#315164"),1));p.drawRect(left,top,w,h)
        if len(self.rows)<2:
            p.setPen(QColor("#8fb3c5"));p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"开始仿真后显示趋势");p.end();return
        if self.kind=="business":
            names=("落地需求","已送达业务","可用链路容量");colors=("#a8c4d4","#32e28b","#24d7ff")
        elif self.kind=="priority_business":
            names=("重点需求","总送达");colors=("#f1f8ff","#42f58d")
        elif self.kind=="planned_priority":
            names=("重点需求","规划送达");colors=("#f1f8ff","#42f58d")
        elif self.kind=="priority_delay":
            names=("重点区域业务平均时延",);colors=("#ffd45a",)
        elif self.kind=="rain_rate":
            names=("平均雨强","最大雨强","最小雨强");colors=("#41d5ff","#ffd45a","#69df9e")
        elif self.kind=="rain_rate_station":
            names=("站点雨强",);colors=("#41d5ff",)
        elif self.kind=="rain_fade":
            names=("平均雨衰","最大雨衰","最小雨衰");colors=("#a99bff","#ff6a92","#69df9e")
        else:
            names=("加权平均时延","P95 时延");colors=("#ffd45a","#ff6a92")
        rows=self.rows;t0,t1=rows[0][0],rows[-1][0];span=max(t1-t0,1e-6)
        # Capacity and delivered traffic share one unit and must share one
        # vertical scale; dual axes made a lower delivery look larger.
        scale=max((value for row in rows for value in row[1:] if math.isfinite(value)),default=1.) or 1.
        p.setFont(QFont("Microsoft YaHei",8))
        for i in range(5):
            ratio=i/4;y=top+h-int(h*ratio)
            p.setPen(QPen(QColor("#173747"),1));p.drawLine(left,y,left+w,y)
            p.setPen(QColor("#84acbd"));p.drawText(2,y-9,56,18,Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f"{scale*ratio:.1f}")
            x=left+int(w*ratio);p.drawText(x-28,top+h+5,56,18,Qt.AlignmentFlag.AlignCenter,f"{t0+span*ratio:.0f}s")
        unit={"business":"Gb/s","priority_business":"Gb/s","planned_priority":"Gb/s","rain_rate":"mm/h","rain_rate_station":"mm/h","rain_fade":"dB"}.get(self.kind,"ms")
        p.setPen(QColor("#a9d3e2"));p.drawText(5,7,60,20,Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,unit)
        legend_x=left
        series=list(enumerate(zip(names,colors),1))
        for col,(name,color) in series:
            if self.kind=="priority_business":
                pen=QPen(QColor(color),(6,4,2)[col-1],Qt.PenStyle.DotLine if col==3 else Qt.PenStyle.SolidLine)
            elif self.kind=="planned_priority":
                pen=QPen(QColor(color),5 if col==1 else 2,
                         Qt.PenStyle.SolidLine if col==1 else Qt.PenStyle.DotLine)
            else:
                pen=QPen(QColor(color),2,Qt.PenStyle.SolidLine)
            p.setPen(pen);points=[]
            for row in rows:
                if not math.isfinite(row[col]):points.append(None);continue
                x=left+w*max(0.,min(1.,(row[0]-t0)/span));y=top+h-h*max(0.,min(1.,row[col]/scale));points.append((int(x),int(y)))
            for a,b in zip(points,points[1:]):
                if a is None or b is None:continue
                if self.kind=="planned_priority":p.drawLine(a[0],a[1],b[0],a[1]);p.drawLine(b[0],a[1],b[0],b[1])
                else:p.drawLine(a[0],a[1],b[0],b[1])
            p.drawLine(legend_x,19,legend_x+16,19);p.setPen(QColor("#c8e5f2"));p.drawText(legend_x+22,7,100,24,Qt.AlignmentFlag.AlignVCenter,name);legend_x+=125
        if self.hover_index is not None:
            row=rows[self.hover_index];x=left+int(w*max(0.,min(1.,(row[0]-t0)/span)))
            p.setPen(QPen(QColor("#d9f5ff"),1,Qt.PenStyle.DashLine));p.drawLine(x,top,x,top+h)
            label=f"t={row[0]:.1f}s　"+"　".join(f"{name} {value:.3f} {unit}" if math.isfinite(value) else f"{name} 无有效链路" for name,value in zip(names,row[1:]))
            width=min(max(200,self.width()-20),650);bx=max(10,min(x-width//2,self.width()-width-10))
            p.fillRect(bx,top+8,width,25,QColor("#0b3042"));p.setPen(QColor("#e7fbff"));p.drawText(bx+8,top+8,width-16,25,Qt.AlignmentFlag.AlignVCenter,label)
        p.end()


class PointingTrajectoryChart(QWidget):
    """Measured target trajectory and separately marked standby preparation windows."""
    def __init__(self):
        super().__init__();self.samples=[];self.events=[];self.time_range=None;self.setMinimumHeight(175)
    def set_samples(self,samples,time_range=None,events=None):
        self.samples=list(samples);self.events=list(events or []);self.time_range=time_range;self.update()
    def paintEvent(self,_event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.fillRect(self.rect(),QColor("#071825"))
        try:
            left,right,top,bottom=55,46,35,30;w=max(1,self.width()-left-right);h=max(1,self.height()-top-bottom)
            p.setFont(QFont("Microsoft YaHei",8))
            unwrapped=[];last_raw=None;last_az=None
            for time_s,azimuth,elevation,status in self.samples:
                if azimuth is None:
                    unwrapped.append((time_s,None,elevation,status));last_raw=None;continue
                raw=float(azimuth)
                continuous=raw if last_raw is None else last_az+(raw-last_raw+180.)%360.-180.
                unwrapped.append((time_s,continuous,elevation,status))
                last_raw=raw;last_az=continuous
            az_values=[row[1] for row in unwrapped if row[1] is not None]
            az_bottom=90.*math.floor(min(az_values)/90.) if az_values else 0.
            az_top=90.*math.ceil(max(az_values)/90.) if az_values else 360.
            if az_top<=az_bottom:az_top=az_bottom+90.
            for fraction in (0.,.25,.5,.75,1.):
                y=top+int((1.-fraction)*h);p.setPen(QPen(QColor("#1d4051"),1));p.drawLine(left,y,left+w,y)
                p.setPen(QColor("#9abccc"));p.drawText(4,y-9,42,18,Qt.AlignmentFlag.AlignRight,f"{az_bottom+(az_top-az_bottom)*fraction:.0f}°")
                p.setPen(QColor("#e5bb62"));p.drawText(left+w+3,y-9,40,18,Qt.AlignmentFlag.AlignLeft,f"{90*fraction:.0f}°")
            p.setPen(QColor("#26d5f5"));p.drawText(left,5,155,22,Qt.AlignmentFlag.AlignVCenter,"连续方位角（左轴）")
            p.setPen(QColor("#f4c65b"));p.drawText(left+165,5,110,22,Qt.AlignmentFlag.AlignVCenter,"仰角（右轴）")
            p.setPen(QColor("#ff6c83"));p.drawText(left+285,5,190,22,Qt.AlignmentFlag.AlignVCenter,"红色：切星指向过渡")
            p.setPen(QColor("#8fa8b6"));p.drawText(left+480,5,155,22,Qt.AlignmentFlag.AlignVCenter,"灰色：备用待命")
            p.setPen(QColor("#b18cff"));p.drawText(left+635,5,170,22,Qt.AlignmentFlag.AlignVCenter,"紫色：备用预指向")
            if not self.samples and not self.events:
                p.setPen(QColor("#8fb3c5"));p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"选择信关站和天线查看指向轨迹");return
            bounds=[row[0] for row in self.samples]+[value for event in self.events for value in event[:2]]
            t0,t1=self.time_range or (min(bounds),max(bounds));span=max(1.,t1-t0)
            for start,end,kind in self.events:
                x0=left+int(w*(start-t0)/span);x1=left+int(w*(end-t0)/span)
                if kind=="standby":
                    p.fillRect(x0,top,max(2,x1-x0),h,QColor(100,125,140,38))
                    p.setPen(QColor("#a9bfcb"))
                    if x1-x0>42:p.drawText(x0+3,top+3,x1-x0-6,18,Qt.AlignmentFlag.AlignCenter,"备用待命")
                elif kind=="prepoint":
                    p.fillRect(x0,top,max(2,x1-x0),h,QColor(123,92,191,46))
                    p.setPen(QPen(QColor("#b18cff"),1,Qt.PenStyle.DashLine));p.drawLine(x0,top,x0,top+h)
                    p.drawLine(x1,top,x1,top+h)
                    if x1-x0>42:p.drawText(x0+3,top+22,x1-x0-6,18,Qt.AlignmentFlag.AlignCenter,"预指向中")
                elif kind=="transfer":
                    p.setPen(QPen(QColor("#ffcf62"),2,Qt.PenStyle.DashLine));p.drawLine(x0,top,x0,top+h)
            for field,color in ((1,"#26d5f5"),(2,"#f4c65b")):
                previous=None
                for time_s,azimuth,elevation,status in unwrapped:
                    value=azimuth if field==1 else elevation
                    if value is None:previous=None;continue
                    fraction=(value-az_bottom)/(az_top-az_bottom) if field==1 else value/90.
                    x=left+int(w*(time_s-t0)/span);y=top+int(h*(1.-max(0.,min(1.,fraction))))
                    switching=status in ("切星中","切星完成") or (previous is not None and previous[3]=="切星中")
                    if previous is not None:
                        p.setPen(QPen(QColor("#ff6c83" if switching else color),2,
                                      Qt.PenStyle.DashLine if switching else Qt.PenStyle.SolidLine))
                        p.drawLine(previous[0],previous[1],x,y)
                    if status in ("切星中","切星完成") or int(time_s)%60==0:
                        p.setPen(QPen(QColor("#ff6c83" if switching else color),4));p.drawPoint(x,y)
                    previous=(x,y,value,status)
            for tick in range(7):
                seconds=int(round(t0+span*tick/6));x=left+int(w*tick/6)
                p.setPen(QColor("#9abccc"));p.drawText(x-22,top+h+4,45,20,Qt.AlignmentFlag.AlignCenter,f"{seconds//60:02d}:{seconds%60:02d}")
        finally:
            p.end()

class SwitchCapabilityChart(QWidget):
    """Required handover time against the configured available time window."""
    def __init__(self):
        super().__init__();self.samples=[];self.time_range=None;self.setMinimumHeight(125)
    def set_samples(self,samples,time_range=None):
        self.samples=list(samples);self.time_range=time_range;self.update()
    def paintEvent(self,_event):
        p=QPainter(self);p.fillRect(self.rect(),QColor("#071825"))
        try:
            left,right,top,bottom=55,46,25,28;w=max(1,self.width()-left-right);h=max(1,self.height()-top-bottom)
            p.setPen(QColor("#b4d5e5"));p.drawText(7,3,260,20,Qt.AlignmentFlag.AlignVCenter,"信道转接或原天线切星耗时 / 时间窗")
            if self.time_range is None and not self.samples:
                p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"当前天线没有切星事件");return
            times=[row[0] for row in self.samples]
            t0,t1=self.time_range or (min(times),max(times));span=max(1.,t1-t0)
            if not self.samples:
                p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"当前天线没有切星事件")
                return
            limit=max(float(row[2]) for row in self.samples);scale=max(limit,max(float(row[1]) for row in self.samples),.1)*1.1
            threshold=top+h-int(h*limit/scale);p.setPen(QPen(QColor("#f5c55b"),1,Qt.PenStyle.DashLine))
            p.drawLine(left,threshold,left+w,threshold);p.drawText(2,threshold-10,50,20,Qt.AlignmentFlag.AlignRight,f"{limit:g}s")
            for time_s,needed,window,angle in self.samples:
                x=left+int(w*(time_s-t0)/span);height=int(h*float(needed)/scale)
                p.fillRect(x-5,top+h-height,10,max(2,height),QColor("#2dd49a" if needed<=window+1e-9 else "#ef6576"))
            for tick in range(7):
                seconds=int(round(t0+span*tick/6));x=left+int(w*tick/6)
                p.setPen(QColor("#d4e7ef"));p.drawText(x-24,top+h+3,48,20,Qt.AlignmentFlag.AlignCenter,f"{seconds//60:02d}:{seconds%60:02d}")
        finally:
            p.end()

class GatewayScopeTabs(QTabBar):
    """Scrollable station tabs with the small data API used by result pages."""
    def __init__(self,parent=None):
        super().__init__(parent);self.setExpanding(False);self.setUsesScrollButtons(True);self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setDrawBase(False);self.setMaximumHeight(34)
        self.setStyleSheet("QTabBar::tab{background:#0a2636;color:#a9cfdd;border:1px solid #174b62;border-right:0;padding:7px 16px;min-width:72px} QTabBar::tab:first{border-top-left-radius:5px;border-bottom-left-radius:5px} QTabBar::tab:last{border-right:1px solid #174b62;border-top-right-radius:5px;border-bottom-right-radius:5px} QTabBar::tab:selected{background:#08718a;color:white;border-color:#28d9f5;font-weight:700} QTabBar::tab:hover:!selected{background:#0d3a4d;color:#d8f7ff}")
    def addItem(self,text,data=None):
        index=self.addTab(text);self.setTabData(index,data);return index
    def itemData(self,index):return self.tabData(index)
    def currentData(self):return self.tabData(self.currentIndex()) if self.currentIndex()>=0 else None
    def clear(self):
        while self.count():self.removeTab(0)
    def findData(self,data):
        for index in range(self.count()):
            if self.tabData(index)==data:return index
        return -1


def _record_route_gap_diagnostic(path, snapshot):
    """Analyze one peak-gap snapshot off the simulation worker thread."""
    started=time.perf_counter()
    try:
        n=snapshot["node_count"];graph=[[] for _ in range(n)]
        for a,b in snapshot["edges"]:
            if 0<=a<n and 0<=b<n:graph[a].append(b);graph[b].append(a)
        ids=[-1]*n;groups=[]
        for start in range(n):
            if ids[start]>=0:continue
            component=len(groups);ids[start]=component;queue=deque([start]);nodes=[]
            while queue:
                node=queue.popleft();nodes.append(node)
                for nxt in graph[node]:
                    if ids[nxt]<0:ids[nxt]=component;queue.append(nxt)
            groups.append(nodes)
        demands=snapshot["demands"];capacities={};used={};delivered={};source_exits={}
        for feeder,rate in snapshot["feeders"]:capacities[feeder]=capacities.get(feeder,0.)+rate
        for source,feeder,amount in snapshot["routes"]:
            used[feeder]=used.get(feeder,0.)+amount;delivered[source]=delivered.get(source,0.)+amount
            source_exits.setdefault(source,set()).add(feeder)
        components={}
        for source,amount in demands.items():
            row=components.setdefault(ids[source],{"demand_gbps":0.,"delivered_gbps":0.,"capacity_gbps":0.,"feeder_count":0})
            row["demand_gbps"]+=amount;row["delivered_gbps"]+=delivered.get(source,0.)
        for feeder,capacity in capacities.items():
            row=components.setdefault(ids[feeder],{"demand_gbps":0.,"delivered_gbps":0.,"capacity_gbps":0.,"feeder_count":0})
            row["capacity_gbps"]+=capacity;row["feeder_count"]+=1
        deficits=sorted(((max(0.,amount-delivered.get(source,0.)),source) for source,amount in demands.items()),reverse=True)
        details=[]
        for gap,source in deficits[:5]:
            if gap<=1e-6:continue
            component=ids[source];feeders={feeder for feeder in capacities if ids[feeder]==component}
            distance={source:0};queue=deque([source]);found=[]
            while queue and feeders:
                node=queue.popleft();hops=distance[node]
                if node in feeders:
                    spare=max(0.,capacities[node]-used.get(node,0.))
                    found.append({"feeder":node,"hops":hops,"capacity_gbps":round(capacities[node],6),
                        "spare_gbps":round(spare,6),"already_used":node in source_exits.get(source,set())})
                    feeders.remove(node)
                for nxt in graph[node]:
                    if nxt not in distance:distance[nxt]=hops+1;queue.append(nxt)
            found.sort(key=lambda row:(row["hops"],-row["spare_gbps"],row["feeder"]))
            spare_rows=[row for row in found if row["spare_gbps"]>1e-6]
            existing=source_exits.get(source,set());slots=max(0,snapshot["exit_limit"]-len(existing))
            reusable=sum(row["spare_gbps"] for row in spare_rows if row["feeder"] in existing)
            additional=sorted((row["spare_gbps"] for row in spare_rows if row["feeder"] not in existing),reverse=True)
            usable=reusable+sum(additional[:slots])
            classification=("no_reachable_feeder" if not found else "spare_feasible_with_exit_limit" if usable+1e-6>=gap
                else "reachable_spare_insufficient_or_exit_limit")
            lat,lon=snapshot["coordinates"][source]
            def ground_distance(station):
                lat1,lat2=math.radians(lat),math.radians(float(station[0]))
                dlat=lat2-lat1;dlon=math.radians(float(station[1])-lon)
                h=math.sin(dlat/2.)**2+math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2.)**2
                return 2.*6371.*math.asin(min(1.,math.sqrt(max(0.,h))))
            nearest_station=min((ground_distance(station) for station in snapshot["stations"]),default=None)
            details.append({"source":source,"satellite_latitude_deg":round(lat,4),"satellite_longitude_deg":round(lon,4),
                "nearest_gateway_surface_km":round(nearest_station,1) if nearest_station is not None else None,
                "demand_gbps":round(demands[source],6),
                "delivered_gbps":round(delivered.get(source,0.),6),"gap_gbps":round(gap,6),
                "priority_gbps":round(snapshot["priority"].get(source,0.),6),"component":component,
                "component_summary":components.get(component,{}),"active_exit_count":len(existing),"free_exit_slots":slots,
                "reachable_feeder_count":len(found),"shortest_topology_hops":found[0]["hops"] if found else None,
                "shortest_spare_hops":spare_rows[0]["hops"] if spare_rows else None,
                "available_spare_with_exit_limit_gbps":round(usable,6),"classification":classification,
                "nearest_feeders":found[:8],"nearest_spare_feeders":spare_rows[:8]})
        append_diagnostic(path,"route_gap_analysis",frame=snapshot["frame"],sim_time_s=snapshot["time"],
            total_gap_gbps=round(snapshot["gap"],6),component_count=len(groups),
            analyzed_source_count=len(details),sources=details,analysis_ms=round((time.perf_counter()-started)*1000,1))
    except Exception as exc:
        append_diagnostic(path,"route_gap_analysis_error",frame=snapshot["frame"],error=f"{type(exc).__name__}: {exc}")


def _gateway_scope_row(combo):
    row=QWidget();layout=QHBoxLayout(row);layout.setContentsMargins(0,0,0,2)
    layout.addWidget(combo,1)
    return row


def _rain_scope_row(selector):
    row=QWidget();layout=QHBoxLayout(row);layout.setContentsMargins(0,0,0,2)
    layout.addWidget(selector,1)
    return row


def _rain_severity_text(value):
    return {"clear":"无明显雨衰","light":"轻度雨衰","moderate":"中度雨衰","heavy":"重度雨衰","轻雨":"轻度雨衰","中雨":"中度雨衰","重雨":"重度雨衰","随机":"随机雨场"}.get(str(value).lower(),str(value or "--"))


def _station_rain_setting_text(value):
    return {"轻雨":"轻雨（预设）","中雨":"中雨（预设）","重雨":"重雨（预设）","随机":"随机雨场（预设）"}.get(str(value),str(value or "--"))


def _export_table_csv(parent,table,default_name):
    if table.rowCount()<=0:
        QMessageBox.information(parent,"导出表格","当前表格没有可导出的数据。")
        return
    suggested=f"{default_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    path,_=QFileDialog.getSaveFileName(parent,"导出表格",suggested,"CSV表格 (*.csv)")
    if not path:return
    if not path.lower().endswith(".csv"):path+=".csv"
    columns=[column for column in range(table.columnCount()) if not table.isColumnHidden(column)]
    try:
        with open(path,"w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow([(table.horizontalHeaderItem(column).text() if table.horizontalHeaderItem(column) else f"第{column+1}列") for column in columns])
            for row in range(table.rowCount()):
                writer.writerow([(table.item(row,column).text() if table.item(row,column) else "") for column in columns])
        QMessageBox.information(parent,"导出完成",f"表格已保存到：\n{path}")
    except OSError as exc:
        QMessageBox.critical(parent,"导出失败",str(exc))


def _table_export_bar(parent,table,default_name):
    bar=QWidget();layout=QHBoxLayout(bar);layout.setContentsMargins(0,0,0,2);layout.addStretch(1)
    button=QPushButton("导出表格");button.setToolTip("将当前表格的中文表头和全部数据导出为CSV文件")
    button.clicked.connect(lambda _checked=False:_export_table_csv(parent,table,default_name));layout.addWidget(button)
    return bar

def _sync_gateway_scope(combo,station_names):
    current=combo.currentData();names=list(station_names or [])
    expected=[None]+list(range(len(names)))
    if combo.count()==len(expected) and [combo.itemData(i) for i in range(combo.count())]==expected:return
    combo.blockSignals(True);combo.clear();combo.addItem("全网汇总",None)
    for gid,name in enumerate(names):combo.addItem(str(name),gid)
    index=combo.findData(current);combo.setCurrentIndex(index if index>=0 else 0);combo.blockSignals(False)


def _gateway_name(station_names,gid):
    return station_names[gid] if 0<=gid<len(station_names) else f"GW-{gid+1:02d}"


def _station_metrics(data,gid):
    planning=data.get("planning") or {};plan=planning.get("active_plan") or {};active=planning.get("active_evaluation") or {}
    planned=[x for x in plan.get("links",[]) if gid is None or int(x.get("gateway",-1))==gid]
    actual=[x for x in active.get("active_links",[]) if gid is None or int(x.get("gateway",-1))==gid]
    planned_feeders={int(x.get("satellite",-1)) for x in planned};actual_feeders={int(x.get("satellite",-1)) for x in actual}
    plan_routes=[r for r in plan.get("routes",[]) if gid is None or int(r.get("feeder",-1)) in planned_feeders]
    execution=planning.get("execution_plan") or plan
    evaluated_routes=active.get("routes")
    route_source=evaluated_routes if evaluated_routes is not None else execution.get("routes",[])
    actual_routes=[r for r in route_source if gid is None or int(r.get("feeder",-1)) in actual_feeders]
    ideal=sum(float(x.get("rate_gbps",0)) for x in planned);capacity=sum(float(x.get("rate_gbps",0)) for x in actual)
    scheduled=sum(float(x.get("scheduled_gbps",0)) for x in actual);demand=sum(float(r.get("demand_gbps",0)) for r in plan_routes)
    rain=[float(x.get("rain_actual_db",0)) for x in actual]
    weighted=sum(float(r.get("hops",0))*float(r.get("demand_gbps",0)) for r in actual_routes)
    route_demand=sum(float(r.get("demand_gbps",0)) for r in actual_routes)
    delays=sorted((float(r.get("propagation_delay_ms",float(r.get("distance_km",0))/299.792458)),float(r.get("demand_gbps",0))) for r in actual_routes)
    average_delay=sum(delay*demand_value for delay,demand_value in delays)/max(route_demand,1e-12) if delays else 0.;p95_delay=0.;cumulative=0.
    for delay,demand_value in delays:
        cumulative+=demand_value
        if cumulative>=.95*route_demand:p95_delay=delay;break
    planned_delays=sorted((float(r.get("propagation_delay_ms",float(r.get("distance_km",0))/299.792458)),float(r.get("demand_gbps",0))) for r in plan_routes)
    planned_demand=sum(x[1] for x in planned_delays);planned_average_delay=sum(x[0]*x[1] for x in planned_delays)/max(planned_demand,1e-12) if planned_delays else 0.;planned_p95_delay=0.;cumulative=0.
    for delay,demand_value in planned_delays:
        cumulative+=demand_value
        if cumulative>=.95*planned_demand:planned_p95_delay=delay;break
    carrying_planned=[r for r in plan_routes if float(r.get("demand_gbps",0))>1e-9]
    carrying_actual=[r for r in actual_routes if float(r.get("demand_gbps",0))>1e-9]
    planned_average_hops=sum(float(r.get("hops",0)) for r in carrying_planned)/len(carrying_planned) if carrying_planned else 0.
    planned_weighted_hops=sum(float(r.get("hops",0))*float(r.get("demand_gbps",0)) for r in plan_routes)/max(planned_demand,1e-12) if plan_routes else 0.
    return {"planned":planned,"actual":actual,"plan_routes":plan_routes,"actual_routes":actual_routes,
            "ideal":ideal,"capacity":capacity,"scheduled":scheduled,"demand":demand,
            "capacity_ratio":capacity/max(ideal,1e-12) if planned else 0.,
            "route_ratio":len(actual_routes)/max(len(plan_routes),1) if plan_routes else 1.,
            "rain_average":sum(rain)/len(rain) if rain else 0.,"rain_max":max(rain) if rain else 0.,
            "average_delay_ms":average_delay,"p95_delay_ms":p95_delay,"maximum_delay_ms":max((x[0] for x in delays),default=0.),
            "planned_average_delay_ms":planned_average_delay,"planned_p95_delay_ms":planned_p95_delay,"planned_maximum_delay_ms":max((x[0] for x in planned_delays),default=0.),
            "planned_average_hops":planned_average_hops,"planned_weighted_hops":planned_weighted_hops,
            "average_hops":sum(float(r.get("hops",0)) for r in carrying_actual)/len(carrying_actual) if carrying_actual else 0.,
            "weighted_hops":weighted/max(route_demand,1e-12) if actual_routes else 0.}


def _result_history_snapshot(data):
    """Keep only the measurements consumed by result-page history."""
    planning=data.get("planning") or {}
    plan=planning.get("active_plan") or {}
    active=planning.get("active_evaluation") or {}
    link_fields=("gateway","satellite","rate_gbps","scheduled_gbps","rain_actual_db","rain_rate_mmh")
    route_fields=("source","feeder","demand_gbps","hops","distance_km","propagation_delay_ms")
    compact=lambda rows,fields:[{key:row[key] for key in fields if key in row} for row in rows]
    active_fields=("route_available_ratio","theoretical_deliverable_gbps","route_capacity_gap_gbps")
    scalar_context={key:value for key,value in (planning.get("decision_context") or {}).items()
                    if isinstance(value,(str,int,float,bool)) or value is None}
    scalar_context["priority_region_status"]=(planning.get("decision_context") or {}).get("priority_region_status",{})
    return {"index":data.get("index"),"time_s":data.get("time_s",0.),"planning":{
        "active_plan":{"links":compact(plan.get("links",[]),link_fields),
                       "routes":compact(plan.get("routes",[]),route_fields)},
        "active_evaluation":{**{key:active[key] for key in active_fields if key in active},
            "active_links":compact(active.get("active_links",[]),link_fields),
            "routes":compact(active.get("routes",[]),route_fields)},
        "decision_context":scalar_context,
        "delivered_gbps":planning.get("delivered_gbps",0.),
        "connection_change_count":planning.get("connection_change_count",0),
        "planning_event":planning.get("planning_event",False),
        "action":planning.get("action","")}}


def _delivery_gap_reason(active,demand,delivered,route_ratio):
    gap=max(0.,float(demand)-float(delivered))
    if gap<=.001:return "需求已满足"
    deliverable=float((active or {}).get("theoretical_deliverable_gbps",delivered))
    link_gap=max(0.,float(demand)-deliverable)
    allocation_gap=max(0.,float((active or {}).get("route_capacity_gap_gbps",deliverable-delivered)))
    parts=[]
    if route_ratio<.999:parts.append(f"无有效路径卫星占比 {100*(1-route_ratio):.1f}%")
    if link_gap>.001:parts.append(f"连通范围内馈电容量缺口 {link_gap:.3f} Gb/s")
    if allocation_gap>.001:parts.append(f"路径容量分配缺口 {allocation_gap:.3f} Gb/s")
    return "；".join(parts) if parts else f"业务分配缺口 {gap:.3f} Gb/s"


class PlanningResultsWidget(QWidget):
    """Show slow-loop planning generations and the active resource plan."""
    def __init__(self):
        super().__init__();layout=QVBoxLayout(self);layout.setContentsMargins(12,48,12,12);layout.setSpacing(8)
        self.gateway_scope=GatewayScopeTabs();self.gateway_scope.currentChanged.connect(lambda _index:self._scope_changed())
        self.latest_data=None;self.station_names=[];self.deployment_result={};self.plan_history=[]
        self.offline_catalog=[];self.offline_visible_indices=[];self.selected_offline_index=None
        self.rain_scope=GatewayScopeTabs()
        for title,value in (("全部方案",None),("各站设置","站点配置")):self.rain_scope.addItem(title,value)
        self.rain_scope.currentChanged.connect(lambda _index:self._render_offline_catalog())
        self.summary=QLabel("慢环规划将在开始仿真后生成");self.summary.setObjectName("planningKpi");self.summary.setWordWrap(True)
        self.plans=QTableWidget(0,11);self.plans.setHorizontalHeaderLabels(["生效时段","雨衰工况","使用信关站","馈电链路","链路总容量 Gb/s","落地需求 Gb/s","规划可落地 Gb/s","规划满足率","平均时延 ms","P95时延 ms","校核结果"])
        self.plan_links=QTableWidget(0,10);self.plan_links.setHorizontalHeaderLabels(["馈电链路编号","信关站","馈电卫星","当前仰角 °","规划雨衰 dB","Es/N0 dB","调制编码","容量 Gb/s","站点雨况设定","卫星 TLE"])
        self.plan_links.horizontalHeaderItem(8).setToolTip("站点配置的合成雨况，不代表该时刻的实际雨强或当前雨衰等级")
        self.plan_routes=QTableWidget(0,6);self.plan_routes.setHorizontalHeaderLabels(["业务卫星","规划馈电卫星","ISL跳数","路径距离 km","业务 Gb/s","传播时延 ms"])
        for table in (self.plans,self.plan_links,self.plan_routes):
            self._style_table(table)
        link_header=self.plan_links.horizontalHeader();link_header.setStretchLastSection(False)
        link_header.setSectionResizeMode(0,QHeaderView.ResizeMode.Fixed);self.plan_links.setColumnWidth(0,245)
        for column in range(1,8):link_header.setSectionResizeMode(column,QHeaderView.ResizeMode.Stretch)
        link_header.setSectionResizeMode(8,QHeaderView.ResizeMode.Fixed);self.plan_links.setColumnWidth(8,96)
        link_header.setSectionResizeMode(9,QHeaderView.ResizeMode.Fixed);self.plan_links.setColumnWidth(9,100)
        self.plan_links.horizontalHeaderItem(3).setToolTip("本列按当前结果标注仰角口径；它不是参数页设置的最低可用仰角")
        self.plan_links.horizontalHeaderItem(4).setToolTip("规划计算采用的雨衰值，单位 dB")
        self.plans.cellClicked.connect(lambda row,_column:self._show_offline_plan_links(row))
        self.plan_links.cellClicked.connect(self._show_tle_cell)
        self.slow_title=QLabel("慢周期站星规划");self.slow_title.setStyleSheet("font-size:14px;font-weight:700;color:#63e8ff")
        self.plans_label=QLabel("规划批次");self.links_label=QLabel("规划馈电链路");self.routes_label=QLabel("逐跳路径用于内部可达性校核；请在地图点击卫星按需查看")
        self.dual_links_label=QLabel("双链路：尚无规划数据")
        self.dual_links_label.setWordWrap(True)
        self.dual_links_label.setStyleSheet("color:#f4d37a;font-weight:600")
        self.dual_links_only=QCheckBox("仅看双链路")
        self.dual_links_only.toggled.connect(lambda _checked:self._show_offline_plan_index(self.selected_offline_index) if self.selected_offline_index is not None else None)
        layout.addWidget(_gateway_scope_row(self.gateway_scope));layout.addWidget(_rain_scope_row(self.rain_scope))
        self.result_tabs=QTabWidget();self.result_tabs.setDocumentMode(True);self.result_tabs.setObjectName("planningResultTabs")
        batch_page=QWidget();batch_layout=QVBoxLayout(batch_page);batch_layout.setContentsMargins(8,8,8,8);batch_layout.setSpacing(7)
        batch_layout.addWidget(self.slow_title);batch_layout.addWidget(self.summary);batch_layout.addWidget(self.plans_label);batch_layout.addWidget(_table_export_bar(self,self.plans,"规划批次"));batch_layout.addWidget(self.plans,1)
        link_page=QWidget();link_layout=QVBoxLayout(link_page);link_layout.setContentsMargins(8,8,8,8);link_layout.setSpacing(7)
        self.time_scope=GatewayScopeTabs()
        self.time_scope.currentChanged.connect(lambda _index:self._time_scope_changed())
        link_layout.addWidget(self.time_scope)
        self.slot_scope=GatewayScopeTabs()
        for minute in range(5):self.slot_scope.addItem(f"时隙 +{minute:02d}:00",minute)
        self.slot_scope.currentChanged.connect(lambda _index:self._show_offline_plan_index(self.selected_offline_index) if self.selected_offline_index is not None else None)
        self.slot_scope.hide();link_layout.addWidget(self.slot_scope)
        link_layout.addWidget(self.links_label);link_layout.addWidget(self.dual_links_label);link_layout.addWidget(self.dual_links_only);link_layout.addWidget(_table_export_bar(self,self.plan_links,"规划馈电链路"));link_layout.addWidget(self.plan_links,1);link_layout.addWidget(self.routes_label)
        self.result_tabs.addTab(batch_page,"规划批次")
        priority_page=QWidget();priority_layout=QVBoxLayout(priority_page);priority_layout.setContentsMargins(8,8,8,8)
        self.priority_plan_label=QLabel("重点区域规划业务（Gb/s）")
        self.priority_plan_chart=ResultTrendChart("planned_priority")
        priority_layout.addWidget(self.priority_plan_label);priority_layout.addWidget(self.priority_plan_chart,1)
        self.priority_plan_table=QTableWidget(0,7)
        self.priority_plan_table.setHorizontalHeaderLabels(["时隙","重点区域","需求 Gb/s","规划送达 Gb/s","缺口 Gb/s","满足率","馈电星数"])
        self._style_table(self.priority_plan_table)
        priority_layout.addWidget(self.priority_plan_table,1)
        self.priority_plan_tab_index=self.result_tabs.addTab(priority_page,"重点区域业务")
        self.result_tabs.setTabVisible(self.priority_plan_tab_index,False)
        self.result_tabs.addTab(link_page,"馈电链路")
        pointing_page=QWidget();pointing_layout=QVBoxLayout(pointing_page)
        pointing_layout.setContentsMargins(8,8,8,8);pointing_layout.setSpacing(7)
        self.pointing_summary=QLabel("生成逐时隙规划后显示天线指向连续性")
        self.pointing_summary.setWordWrap(True)
        focus_row=QHBoxLayout();focus_row.addWidget(QLabel("逐副天线"))
        self.pointing_antenna=QComboBox();self.pointing_antenna.setMinimumWidth(190)
        self.pointing_antenna.currentIndexChanged.connect(lambda _index:self._show_pointing_trajectory())
        focus_row.addWidget(self.pointing_antenna);focus_row.addStretch(1)
        self.pointing_chart=PointingTrajectoryChart()
        self.switch_chart=SwitchCapabilityChart()
        self.pointing_detail=QTableWidget(0,6)
        self.pointing_detail.setHorizontalHeaderLabels(["时隙","馈电卫星","方位轴变化 °","俯仰轴变化 °","切换耗时 / 时间窗","状态"])
        self._style_table(self.pointing_detail);self.pointing_detail.setMaximumHeight(195)
        pointing_layout.addLayout(focus_row)
        pointing_layout.addWidget(self.pointing_chart)
        pointing_layout.addWidget(self.switch_chart)
        pointing_layout.addWidget(self.pointing_detail)
        self.result_tabs.addTab(pointing_page,"指向连续性")
        layout.addWidget(self.result_tabs,1)
        self.slow_widgets=(self.slow_title,self.summary,self.plans_label,self.plans,self.links_label,self.plan_links,self.routes_label)
        self.plan_routes.hide()
        self.time_scope.hide()
        for widget in self.slow_widgets:widget.hide()
    @staticmethod
    def _style_table(table):
            table.setAlternatingRowColors(True);table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows);table.setShowGrid(False);table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(28);table.horizontalHeader().setMinimumSectionSize(74);table.horizontalHeader().setDefaultSectionSize(118)
            # ResizeToContents rescanned every cell whenever live tables were
            # refreshed, which visibly blocked the GUI on link-heavy frames.
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive);table.horizontalHeader().setStretchLastSection(True)
            table.setStyleSheet("QTableWidget{border:1px solid #173e52;alternate-background-color:#0a2231;selection-background-color:#10566f} QHeaderView::section{background:#0d3043;color:#74e9ff;border:0;border-right:1px solid #1a5068;padding:7px 9px;font-weight:600} QTableWidget::item{padding:4px 8px;border-bottom:1px solid #102f40}")
    @staticmethod
    def _fill(table,row,values):
        table.insertRow(row)
        for col,value in enumerate(values):
            item=QTableWidgetItem(str(value));item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignHCenter);table.setItem(row,col,item)
    def update_frame(self,data,station_names,render=True):
        self.latest_data=data;self.station_names=list(station_names);_sync_gateway_scope(self.gateway_scope,self.station_names)
        for widget in self.slow_widgets:widget.show()
        planning=data.get("planning") or {};plans=planning.get("plans",[])
        if planning.get("planning_event"):
          event_key=(int(data.get("index",-1)),int(planning.get("generation",0)))
          previous_key=(int(self.plan_history[-1][0].get("index",-2)),int((self.plan_history[-1][0].get("planning") or {}).get("generation",-1))) if self.plan_history else None
          if event_key!=previous_key:self.plan_history.append((data, list(station_names)));self.plan_history=self.plan_history[-200:]
        if render:self._render()
    def _scope_changed(self):
        self._render()
        if self.offline_catalog:self._render_offline_catalog()
    def _render(self):
        if not self.latest_data:return
        data=self.latest_data;station_names=self.station_names;gid=self.gateway_scope.currentData();planning=data.get("planning") or {};plan=planning.get("active_plan") or {}
        metrics=_station_metrics(data,gid);scope="全网" if gid is None else _gateway_name(station_names,gid)
        plan=planning.get("active_plan") or {};demand=float(plan.get("total_demand_gbps",0))
        scope_demand=demand if gid is None else sum(float(r.get("demand_gbps",0)) for r in metrics["plan_routes"])
        if not self.offline_catalog:self.summary.setText(f"{scope} · 第 {planning.get('generation',0)} 批滚动规划　生成 t={planning.get('generated_at_s',0):.2f}s　下次规划 t={planning.get('next_planning_time_s',0):.2f}s\n预测窗口 {planning.get('planning_horizon_s',0):g}s　时间片 {planning.get('planning_slot_s',0):g}s\n规划馈电链路 {len(metrics['planned'])} 条　规划容量 {metrics['ideal']:.3f} Gb/s　经该站出口的可达业务 {scope_demand:.3f} Gb/s\n网络传播时延（服务卫星→信关站） 加权平均 {metrics['planned_average_delay_ms']:.3f} ms / P95 {metrics['planned_p95_delay_ms']:.3f} ms / 最大 {metrics['planned_maximum_delay_ms']:.3f} ms")
        if not self.offline_catalog:
            self.plans.setRowCount(0)
            history=self.plan_history or [(data,station_names)]
            for event,event_names in history:
                ep=event.get("planning") or {};em=_station_metrics(event,gid);eplan=ep.get("active_plan") or {}
                if gid is not None and not em["planned"]:continue
                usage="；".join(f"{_gateway_name(event_names,int(x['gateway']))} {x['used']}/{x['available']}" for x in eplan.get("station_usage",[]) if gid is None or int(x.get("gateway",-1))==gid)
                delivered=sum(float(r.get('demand_gbps',0)) for r in em['plan_routes']);demand=float(eplan.get('total_demand_gbps',0));ratio=100*delivered/max(demand,1e-12)
                self._fill(self.plans,self.plans.rowCount(),[f"t={event['time_s']:.2f}s",f"第{ep.get('generation',0)}次",eplan.get("gateway_count",0),len(em["planned"]),f"{em['ideal']:.3f}",f"{demand:.3f}",f"{delivered:.3f}",f"{ratio:.1f}%",f"{em['planned_average_delay_ms']:.3f}",f"{em['planned_p95_delay_ms']:.3f}","执行中"])
        if not self.offline_catalog:
            self.plan_links.horizontalHeaderItem(3).setText("当前仰角 °")
            self.plan_links.horizontalHeaderItem(3).setToolTip("当前仿真时刻卫星相对信关站的实际仰角")
            self.plan_links.setRowCount(0)
            for i,x in enumerate(metrics["planned"]):
                gid=int(x.get("gateway",0));name=station_names[gid] if gid<len(station_names) else f"GW-{gid+1:02d}"
                self._fill(self.plan_links,i,[f"GW-{gid+1:02d}/SAT-{int(x.get('satellite',0))+1:05d}",name,f"SAT-{int(x.get('satellite',0))+1:05d}",f"{x.get('elevation_deg',0):.2f}°",f"{x.get('rain_attenuation_db',0):.2f}",f"{x.get('snr_db',0):.2f}",x.get("modcod","--"),f"{x.get('rate_gbps',0):.3f}",_station_rain_setting_text(x.get("rain_severity","--")),"—"])
        self._render_deployment()
    def set_gateway_deployment(self,result):
        self.deployment_result=result or {};self._render_deployment()
    def _show_tle_cell(self,row,column):
        if column!=9:return
        item=self.plan_links.item(row,column)
        tle=item.data(Qt.ItemDataRole.UserRole) if item else None
        if tle:QMessageBox.information(self,"卫星 TLE",f"{tle['name']}\n{tle['line1']}\n{tle['line2']}")
    def set_offline_catalog(self,catalog):
        self.offline_catalog=list(catalog or []);self.selected_offline_index=None
        # Build epoch tabs from the loaded plans so stale 30-minute labels
        # cannot select a nonexistent period in a shorter simulation.
        epoch_starts=sorted({int(float(plan.get("valid_from_s",0))) for plan in self.offline_catalog})
        self.time_scope.blockSignals(True)
        while self.time_scope.count():self.time_scope.removeTab(self.time_scope.count()-1)
        for start in epoch_starts:self.time_scope.addItem(f"{start//60:02d}:{start%60:02d}",start)
        if epoch_starts:self.time_scope.setCurrentIndex(0)
        self.time_scope.blockSignals(False)
        grades=list(dict.fromkeys(str(row.get("rain_grade","")) for row in self.offline_catalog))
        self.rain_scope.blockSignals(True)
        while self.rain_scope.count():self.rain_scope.removeTab(self.rain_scope.count()-1)
        self.rain_scope.addItem("全部工况",None)
        for grade in grades:self.rain_scope.addItem(grade,grade)
        self.rain_scope.setCurrentIndex(0);self.rain_scope.blockSignals(False)
        self._render_offline_catalog()
        self.time_scope.setVisible(bool(self.offline_catalog))
        total_ms=float(self.offline_catalog[0].get("batch_total_calculation_ms",0)) if self.offline_catalog else 0
        source="基础数据缓存复用" if self.offline_catalog and self.offline_catalog[0].get("planning_cache_reused") else "本次重新计算"
        average_ms=sum(float(row.get("calculation_ms",0)) for row in self.offline_catalog)/max(1,len(self.offline_catalog))
        self.summary.setText(f"离线规划完成：{len(grades)}种雨况 × 2个五分钟时段，共 {len(self.offline_catalog)} 个方案。\n来源：{source}　批次总耗时 {total_ms/1000:.2f} s　单方案平均 {average_ms/1000:.2f} s。仿真只执行所选方案，不触发紧急规划。")
        if self.offline_catalog:
            first=self.offline_catalog[0]
            mode=("逐时隙换星 · 联网预报" if first.get("rain_field")=="forecast"
                  else "逐时隙换星 · 空间雨强场" if first.get("selection_strategy")=="slot_tracking"
                  else "容量时延加权策略" if first.get("selection_strategy")=="window_margin"
                  else "容量可行优先时延策略")
            self.summary.setText(self.summary.text()+f"\n{mode}")
        for widget in self.slow_widgets:widget.show()
    def _render_offline_catalog(self):
        if not self.offline_catalog:return
        grade=self.rain_scope.currentData();gateway_filter=self.gateway_scope.currentData();self.plans.setRowCount(0)
        headers=["生效时段","雨衰工况","使用信关站","馈电链路","链路总容量 Gb/s","落地需求 Gb/s","规划可落地 Gb/s","规划满足率","平均时延 ms","P95时延 ms","校核结果"]
        if gateway_filter is not None:
            headers[4]="本站起始时隙容量 Gb/s";headers[5]="全网需求 Gb/s";headers[6]="经本站落地 Gb/s";headers[7]="本站贡献率";headers[10]="本站承载"
        self.plans.setHorizontalHeaderLabels(headers)
        self.offline_visible_indices=[index for index,plan in enumerate(self.offline_catalog) if grade is None or plan.get("rain_grade")==grade]
        for index in self.offline_visible_indices:
            plan=self.offline_catalog[index]
            if gateway_filter is None:
                gateway_count=plan.get("gateway_count",0);link_count=len(plan.get("links",[]))
                capacity=float(plan.get("total_capacity_gbps",0));delivered=float(plan.get("reachable_demand_gbps",0))
                ratio=100*float(plan.get("planned_delivery_ratio",0))
                average_delay=float(plan.get("business_propagation_delay_ms",0));p95_delay=float(plan.get("p95_propagation_delay_ms",0))
                if "slot_min_delivery_ratio" in plan:
                    minimum=100*float(plan["slot_min_delivery_ratio"])
                    result=f"阶段最低 {minimum:.1f}% · t={float(plan.get('slot_worst_phase_start_s',0)):.0f}s"
                else:
                    result=("达到送达目标" if plan.get("delivery_target_satisfied") else f"未送达 {float(plan.get('delivery_gap_gbps',0)):.3f} Gb/s")
            else:
                links=[link for link in plan.get("links",[]) if int(link.get("gateway",-1))==gateway_filter]
                feeders={int(link.get("satellite",-1)) for link in links}
                routes=[route for route in plan.get("routes",[]) if int(route.get("feeder",-1)) in feeders]
                gateway_count=int(bool(links));link_count=len(links)
                capacity=sum(float(link.get("rate_gbps",0)) for link in links)
                delivered=sum(float(route.get("demand_gbps",0)) for route in routes)
                delays=sorted((float(route.get("propagation_delay_ms",0)),float(route.get("demand_gbps",0))) for route in routes)
                average_delay=sum(delay*amount for delay,amount in delays)/delivered if delivered>0 else 0.
                p95_delay=0.;cumulative=0.
                for delay,amount in delays:
                    cumulative+=amount
                    if cumulative>=.95*delivered:p95_delay=delay;break
                ratio=100*delivered/max(float(plan.get("total_demand_gbps",0)),1e-12)
                result=f"承载 {delivered:.3f}/{capacity:.3f} Gb/s" if links else "本站无馈电链路"
            self._fill(self.plans,self.plans.rowCount(),[
                f"{int(plan.get('valid_from_s',0)//60):02d}:00",_rain_severity_text(plan.get("rain_grade","--")),gateway_count,link_count,
                f"{capacity:.3f}",f"{float(plan.get('total_demand_gbps',0)):.3f}",f"{delivered:.3f}",
                f"{ratio:.1f}%",f"{average_delay:.3f}",f"{p95_delay:.3f}",result])
        scope="全网" if gateway_filter is None else _gateway_name(self.station_names,gateway_filter)
        self.summary.setText(f"离线规划方案 · {scope} · {len(self.offline_visible_indices)} 个五分钟时段；本站指标取各时段起始时隙，贡献率以全网落地需求为分母。" if gateway_filter is not None else f"离线规划方案 · 全网 · {len(self.offline_visible_indices)} 个五分钟时段。")
        if self.offline_visible_indices:
            selected=self.selected_offline_index if self.selected_offline_index in self.offline_visible_indices else next((index for index in self.offline_visible_indices if int(float(self.offline_catalog[index].get("valid_from_s",-1)))==self.time_scope.currentData()),self.offline_visible_indices[0])
            row=self.offline_visible_indices.index(selected);self.plans.selectRow(row);self._show_offline_plan_links(row)
        self._render_pointing_continuity()
        self._render_priority_plan()

    def _render_priority_plan(self):
        grade=self.rain_scope.currentData()
        plans=[plan for plan in self.offline_catalog if grade is None or plan.get("rain_grade")==grade]
        if grade is None and plans:
            shown_grade=plans[0].get("rain_grade")
            plans=[plan for plan in plans if plan.get("rain_grade")==shown_grade]
        slots=sorted((slot for plan in plans for slot in (plan.get("slot_plans") or [plan])),
                     key=lambda slot:float(slot.get("valid_from_s",0)))
        self.priority_plan_chart.clear()
        self.priority_plan_table.setRowCount(0)
        for slot in slots:
            self.priority_plan_chart.append_values(float(slot.get("valid_from_s",0)),
                max(0.,float(slot.get("priority_demand_gbps",0))),
                max(0.,float(slot.get("priority_delivered_gbps",0))))
            for name,region in (slot.get("priority_region_delivery") or {}).items():
                demand=max(0.,float(region.get("demand_gbps",0)))
                delivered=max(0.,float(region.get("delivered_gbps",0)))
                minute=int(float(slot.get("valid_from_s",0))//60)
                self._fill(self.priority_plan_table,self.priority_plan_table.rowCount(),[
                    f"{minute:02d}:00",name,f"{demand:.3f}",f"{delivered:.3f}",
                    f"{max(0.,demand-delivered):.3f}",f"{100*min(1.,delivered/demand):.1f}%" if demand else "—",
                    str(region.get("feeder_count",0))])
        if slots:
            last=slots[-1];end_time=float(last.get("valid_until_s",float(last.get("valid_from_s",0))+60.))
            self.priority_plan_chart.append_values(end_time,
                max(0.,float(last.get("priority_demand_gbps",0))),
                max(0.,float(last.get("priority_delivered_gbps",0))))
        has_business=any(float(slot.get("priority_demand_gbps",0))>0 for slot in slots)
        self.result_tabs.setTabVisible(self.priority_plan_tab_index,has_business)
        if slots:
            self.priority_plan_label.setText(f"重点区域规划业务 · {_rain_severity_text(slots[0].get('rain_grade','--'))} · 每段水平线代表一个一分钟规划时隙（Gb/s）")

    def _render_pointing_continuity(self):
        gateway_filter=self.gateway_scope.currentData();grade=self.rain_scope.currentData()
        plans=[plan for plan in self.offline_catalog if grade is None or plan.get("rain_grade")==grade]
        slots=sorted((slot for plan in plans for slot in (plan.get("slot_plans") or [plan])),
                     key=lambda slot:float(slot.get("valid_from_s",0)))
        # The current catalog normally contains one weather scenario. If more
        # are present, the active weather tab selects the shown timeline.
        if grade is None and slots:
            chosen_grade=slots[0].get("rain_grade")
            slots=[slot for slot in slots if slot.get("rain_grade")==chosen_grade]
        if not slots:
            self.pointing_antenna.clear();self.pointing_chart.set_samples([]);self.switch_chart.set_samples([]);self.pointing_detail.setRowCount(0)
            self.pointing_summary.setText("暂无逐时隙指向数据")
            return
        timeline=[];by_time={}
        for slot in slots:
            time_s=int(float(slot.get("valid_from_s",0)))
            if time_s not in by_time:timeline.append(time_s)
            by_time[time_s]=slot
        keys=sorted({(int(link["gateway"]),int(link["antenna_id"]))
                     for slot in by_time.values() for link in slot.get("links",[])
                     if "antenna_id" in link and (gateway_filter is None or int(link["gateway"])==gateway_filter)})
        self._pointing_times=timeline;self._pointing_by_time=by_time
        previous_focus=self.pointing_antenna.currentData()
        self.pointing_antenna.blockSignals(True);self.pointing_antenna.clear()
        for gateway,antenna_id in keys:
            self.pointing_antenna.addItem(f"{_gateway_name(self.station_names,gateway)} / 天线 {antenna_id+1:02d}",(gateway,antenna_id))
        chosen_focus=self.pointing_antenna.findData(previous_focus)
        if chosen_focus>=0:self.pointing_antenna.setCurrentIndex(chosen_focus)
        self.pointing_antenna.blockSignals(False)
        self._show_pointing_trajectory()
        limit=float(slots[0].get("pointing_limit_deg",0))
        changes=0;standby_changes=0;largest_az=0.;largest_el=0.;exceeded=0;reentries=0;maximum_switch_s=0.
        for gateway,antenna_id in keys:
            seen=False
            for time_s in timeline:
                link=next((item for item in by_time[time_s].get("links",[])
                           if int(item.get("gateway",-1))==gateway and int(item.get("antenna_id",-1))==antenna_id),None)
                if link is None:continue
                standby_changes+=int(link.get("handover_from_antenna_id") is not None)
                maximum_switch_s=max(maximum_switch_s,float(link.get("estimated_switch_s") or 0))
                angle=link.get("pointing_change_deg")
                if angle is None:reentries+=int(seen)
                else:
                    angle=float(angle);exceeded+=int(limit>0 and angle>limit+1e-6)
                    largest_az=max(largest_az,float(link.get("azimuth_change_deg") or 0))
                    largest_el=max(largest_el,float(link.get("elevation_change_deg") or 0))
                    changes+=int(link.get("handover_status")=="切星")
                    maximum_switch_s=max(maximum_switch_s,float(link.get("estimated_switch_s") or 0))
                seen=True
        rejected=sum(int(slot.get("unassignable_link_count",0)) for slot in by_time.values())
        mode="电子波束" if slots[0].get("antenna_steering_type")=="electronic" else "机械双轴"
        window=float(slots[0].get("switch_window_s",0))
        angle_rule=f"额外角度上限 {limit:g}°" if limit>0 else "无额外角度上限"
        scan_rule=f" · 电子扫描离天顶 ≤{float(slots[0].get('electronic_scan_from_zenith_deg',0)):g}°" if mode=="电子波束" else ""
        self.pointing_summary.setText(f"{mode} · {len(keys)} 副天线 · 原天线切星 {changes} 次 / 备用天线转接 {standby_changes} 次 · 最大方位轴变化 {largest_az:.2f}° / 俯仰轴变化 {largest_el:.2f}° · 最长估计切换 {maximum_switch_s:.2f}/{window:g}s{scan_rule} · 不可分配链路 {rejected} 条。选择天线查看逐秒指向和切换耗时。")
    def _show_pointing_trajectory(self):
        key=self.pointing_antenna.currentData();table=self.pointing_detail;table.setRowCount(0)
        if key is None:
            self.pointing_chart.set_samples([]);self.switch_chart.set_samples([]);return
        gateway,antenna_id=key;samples=[];switches=[];events=[];detail_rows=[]
        for time_s in getattr(self,"_pointing_times",[]):
            slot=self._pointing_by_time[time_s]
            trace=(slot.get("pointing_traces") or {}).get(f"{gateway}:{antenna_id}")
            if trace:
                samples.extend((float(row[0]),float(row[1]),float(row[2]),str(row[3])) for row in trace)
            link=next((row for row in slot.get("links",[])
                       if int(row.get("gateway",-1))==gateway and int(row.get("antenna_id",-1))==antenna_id),None)
            if link is None:
                if not trace:samples.append((time_s,None,None,"空闲"))
                next_time=next((later for later in self._pointing_times if later>time_s),None)
                next_link=(next((row for row in self._pointing_by_time[next_time].get("links",[])
                                 if int(row.get("gateway",-1))==gateway and int(row.get("antenna_id",-1))==antenna_id),None)
                           if next_time is not None else None)
                prepoint_start=next_link.get("prepoint_start_s") if next_link is not None else None
                standby=prepoint_start is not None and time_s<=float(prepoint_start)<float(next_time)
                if standby and float(prepoint_start)>time_s:
                    events.append((float(time_s),float(prepoint_start),"standby"))
                    detail_rows.append((float(time_s),[f"{time_s//60:02d}:{time_s%60:02d}","—","—","—","—","备用待命（未承载链路）"]))
                values=[f"{time_s//60:02d}:{time_s%60:02d}","—","—","—","—","备用待命" if standby else "空闲"]
            else:
                azimuth=link.get("azimuth_deg");elevation=link.get("pointing_elevation_deg",link.get("elevation_deg"));change=link.get("pointing_change_deg")
                status=str(link.get("handover_status","持续跟踪"))
                if (status=="切星" or link.get("handover_from_antenna_id") is not None) and link.get("estimated_switch_s") is not None:
                    switches.append((time_s,float(link["estimated_switch_s"]),
                                     float(link.get("switch_window_s",0)),float(change or 0)))
                if not trace:samples.append((time_s,float(azimuth) if azimuth is not None else None,
                                           float(elevation) if elevation is not None else None,status))
                prepoint_start=link.get("prepoint_start_s");prepoint_ready=link.get("prepoint_ready_s")
                if prepoint_start is not None and prepoint_ready is not None:
                    start=float(prepoint_start);ready=float(prepoint_ready)
                    events.append((start,ready,"prepoint"))
                    detail_rows.append((start,[f"{int(start)//60:02d}:{int(start)%60:02d}",
                        f"SAT-{int(link['satellite'])+1:05d}","—","—",f"{ready-start:.2f} s",
                        "备用预指向窗口起点（仅估算，未记录轴轨迹）"]))
                    detail_rows.append((ready,[f"{int(ready)//60:02d}:{int(ready)%60:02d}",
                        f"SAT-{int(link['satellite'])+1:05d}","—","—","—","备用预指向就绪"]))
                if link.get("handover_from_antenna_id") is not None:
                    transfer=float(link.get("estimated_switch_s") or 0.)
                    events.append((float(time_s),float(time_s)+transfer,"transfer"))
                    status=f"天线 {int(link['handover_from_antenna_id'])+1:02d} → {antenna_id+1:02d} 转接；旧星 SAT-{int(link.get('previous_satellite',0))+1:05d}"
                values=[f"{time_s//60:02d}:{time_s%60:02d}",f"SAT-{int(link['satellite'])+1:05d}",
                        f"{float(link['azimuth_change_deg']):.2f}" if link.get("azimuth_change_deg") is not None else "—",
                        f"{float(link['elevation_change_deg']):.2f}" if link.get("elevation_change_deg") is not None else "—",
                         f"{float(link['estimated_switch_s']):.2f} / {float(link.get('switch_window_s',0)):g} s" if link.get("estimated_switch_s") is not None else "—",status]
            detail_rows.append((float(time_s),values))
        for _time,values in sorted(detail_rows,key=lambda item:item[0]):self._fill(table,table.rowCount(),values)
        bounds=[row[0] for row in samples]+[value for event in events for value in event[:2]]
        time_range=(min(bounds),max(bounds)) if bounds else None
        self.pointing_chart.set_samples(samples,time_range,events)
        self.switch_chart.set_samples(switches,time_range)
    def _show_offline_plan_links(self,row):
        if not (0<=int(row)<len(self.offline_visible_indices)):return
        self._show_offline_plan_index(self.offline_visible_indices[int(row)])
    def _time_scope_changed(self):
        if not self.offline_catalog:return
        time_s=self.time_scope.currentData();grade=self.rain_scope.currentData()
        index=next((i for i,plan in enumerate(self.offline_catalog)
                    if int(float(plan.get("valid_from_s",-1)))==time_s and (grade is None or plan.get("rain_grade")==grade)),None)
        if index is not None:
            if index in self.offline_visible_indices:self.plans.selectRow(self.offline_visible_indices.index(index))
            self._show_offline_plan_index(index)
    def _show_offline_plan_index(self,index):
        if not (0<=int(index)<len(self.offline_catalog)):return
        self.selected_offline_index=int(index);plan=self.offline_catalog[self.selected_offline_index];self.plan_links.setRowCount(0)
        epoch_start=int(float(plan.get("valid_from_s",0)))
        self.slot_scope.setVisible(bool(plan.get("slot_plans")))
        if plan.get("slot_plans"):
            self.plan_links.horizontalHeaderItem(3).setText("时隙采样最低仰角 °")
            self.plan_links.horizontalHeaderItem(3).setToolTip("当前一分钟时隙起点与末端两次采样仰角的较小值；不是配置的最低可用仰角")
            slot_index=min(len(plan["slot_plans"])-1,int(self.slot_scope.currentData() or 0))
            plan=plan["slot_plans"][slot_index]
        else:
            self.plan_links.horizontalHeaderItem(3).setText("窗口采样最低仰角 °")
            self.plan_links.horizontalHeaderItem(3).setToolTip("当前五分钟窗口内各采样仰角的最小值；不是配置的最低可用仰角")
        time_index=self.time_scope.findData(epoch_start)
        if time_index>=0:
            self.time_scope.blockSignals(True);self.time_scope.setCurrentIndex(time_index);self.time_scope.blockSignals(False)
        gateway_filter=self.gateway_scope.currentData()
        all_links=list(plan.get("links",[]))
        by_satellite={}
        for link in all_links:by_satellite.setdefault(int(link.get("satellite",-1)),[]).append(link)
        pairs={sat:group for sat,group in by_satellite.items() if len(group)>=2}
        same_station=sum(len({int(link.get("gateway",-1)) for link in group})==1 for group in pairs.values())
        cross_station=len(pairs)-same_station
        self.dual_links_label.setText(f"双链路卫星 {len(pairs)} 颗（同站 {same_station}、跨站 {cross_station}）；黄色编号标识双链路，P1/P2 为两条独立馈电链路。" if pairs else "本时隙无双链路分配；P1 表示单条馈电链路。")
        links=[link for link in all_links if (gateway_filter is None or int(link.get("gateway",-1))==gateway_filter) and (not self.dual_links_only.isChecked() or int(link.get("satellite",-1)) in pairs)]
        links.sort(key=lambda link:(int(link.get("satellite",-1)),int(link.get("gateway",-1)),int(link.get("feeder_port",1))) if self.dual_links_only.isChecked() else (int(link.get("gateway",-1)),int(link.get("satellite",-1)),int(link.get("feeder_port",1))))
        for row,link in enumerate(links):
            gateway=int(link.get("gateway",0));name=self.station_names[gateway] if gateway<len(self.station_names) else f"GW-{gateway+1:02d}"
            self._fill(self.plan_links,row,[f"GW-{gateway+1:02d}/SAT-{int(link.get('satellite',0))+1:05d}/P{int(link.get('feeder_port',1))}",name,f"SAT-{int(link.get('satellite',0))+1:05d}",f"{float(link.get('elevation_deg',0)):.2f}°",
                f"{float(link.get('rain_attenuation_db',0)):.2f}",f"{float(link.get('snr_db',0)):.2f}",link.get("modcod","--"),
                f"{float(link.get('rate_gbps',0)):.3f}",_station_rain_setting_text(link.get("rain_severity",plan.get("rain_grade","--"))),"查看 TLE" if link.get("tle") else "—"])
            self.plan_links.item(row,9).setData(Qt.ItemDataRole.UserRole,link.get("tle"))
            group=pairs.get(int(link.get("satellite",-1)))
            if group:
                gateways={int(item.get("gateway",-1)) for item in group}
                kind="同站双链路" if len(gateways)==1 else "跨站双链路"
                peer="、".join(f"{self.station_names[int(item['gateway'])] if int(item['gateway'])<len(self.station_names) else 'GW-'+str(int(item['gateway'])+1)}/P{int(item.get('feeder_port',1))}" for item in sorted(group,key=lambda item:int(item.get('feeder_port',1))))
                for column in range(self.plan_links.columnCount()):
                    cell=self.plan_links.item(row,column)
                    if cell:
                        cell.setBackground(QBrush(QColor("#59471d")))
                        cell.setToolTip(f"{kind}：{peer}")
                identifier=self.plan_links.item(row,0)
                font=identifier.font();font.setBold(True);identifier.setFont(font)
                identifier.setForeground(QBrush(QColor("#ffd76a")))
        scope="全网" if gateway_filter is None else _gateway_name(self.station_names,gateway_filter)
        self.links_label.setText(f"规划馈电链路 · {int(float(plan.get('valid_from_s',0))//60):02d}:00 · {_rain_severity_text(plan.get('rain_grade','--'))} · {scope} · {len(links)} 条")
        if plan.get("rain_field") in ("synthetic_field","forecast"):
            regions=plan.get("priority_region_delivery") or {}
            details="；".join(f"{name}：{value['feeder_count']} 星，送达 {value['delivered_gbps']:.3f}/{value['demand_gbps']:.3f} Gb/s" for name,value in regions.items())
            self.links_label.setText(self.links_label.text()+f" | {'联网预报' if plan.get('rain_field')=='forecast' else '空间雨强场'} | {details}")
        if plan.get("selection_strategy")=="window_margin":
            spare=sum(float(link.get("planned_window_spare_gbps",0.)) for link in links)
            self.links_label.setText(self.links_label.text()+f" | \u9884\u8ba1\u5168\u65f6\u6bb5\u5269\u4f59 {spare:.3f} Gb/s")
    def _render_deployment(self):
        pass  # Deployment data remains available to the backend; its page was removed.
    def clear(self):
        for table in (self.plans,self.plan_links,self.plan_routes):table.setRowCount(0)
        self.dual_links_label.setText("双链路：尚无规划数据")
        self.pointing_antenna.clear();self.pointing_detail.setRowCount(0);self.pointing_chart.set_samples([]);self.switch_chart.set_samples([])
        self.priority_plan_chart.clear();self.result_tabs.setTabVisible(self.priority_plan_tab_index,False)
        self.pointing_summary.setText("生成逐时隙规划后显示天线指向连续性")
        self.time_scope.hide()
        self.slot_scope.hide()
        self.summary.setText("慢环规划将在开始仿真后生成")
        self.latest_data=None;self.plan_history=[];self.offline_catalog=[];self.offline_visible_indices=[];self.selected_offline_index=None
        for widget in self.slow_widgets:widget.hide()


class HandoverGraph(QWidget):
    """Per-antenna handover picture with axis changes and live link state."""
    def __init__(self):
        super().__init__();self.rows=[];self.setMinimumWidth(1080)
    def set_rows(self,rows):
        self.rows=list(rows);self.setMinimumHeight(max(100,44+34*len(self.rows)));self.update()
    def paintEvent(self,_event):
        p=QPainter(self)
        try:
            p.fillRect(self.rect(),QColor("#071825"));p.setFont(QFont("Microsoft YaHei",9))
            width=max(1080,self.width());bar_x=565;bar_width=max(180,width-805)
            p.setPen(QColor("#85bbd0"))
            for x,label,w in ((12,"天线",150),(170,"上一颗星",130),(320,"切换",85),(430,"本时隙卫星",130),
                              (bar_x,"轴变化（蓝：方位 0–180°；黄：俯仰 0–90°）",bar_width),(width-180,"实际状态",160)):
                p.drawText(x,9,w,22,Qt.AlignmentFlag.AlignVCenter,label)
            if not self.rows:
                p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"当前没有切星或接入事件")
                return
            for index,row in enumerate(self.rows):
                y=42+index*34;status=str(row.get("status",""))
                p.fillRect(0,y-3,width,32,QColor("#0c2b3b" if index%2==0 else "#091f2d"))
                p.setPen(QColor("#d7ecf5"))
                p.drawText(12,y,150,24,Qt.AlignmentFlag.AlignVCenter,f"{row['station']} / 天线 {row['antenna']+1:02d}")
                p.drawText(170,y,130,24,Qt.AlignmentFlag.AlignVCenter,row["old"])
                p.setPen(QColor("#ffcf62"));p.drawText(320,y,85,24,Qt.AlignmentFlag.AlignVCenter,"→" if row["old"]!="—" else "接入")
                p.setPen(QColor("#d7ecf5"));p.drawText(430,y,130,24,Qt.AlignmentFlag.AlignVCenter,row["new"])
                az=row.get("az");el=row.get("el")
                if az is not None:
                    p.fillRect(bar_x,y+3,round(bar_width*min(180.,max(0.,az))/180.),7,QColor("#24d7ff"))
                    p.setPen(QColor("#a9e9f7"));p.drawText(bar_x+bar_width+5,y-1,60,13,Qt.AlignmentFlag.AlignVCenter,f"{az:.1f}°")
                if el is not None:
                    p.fillRect(bar_x,y+16,round(bar_width*min(90.,max(0.,el))/90.),6,QColor("#ffd45a"))
                    p.setPen(QColor("#ffe5a2"));p.drawText(bar_x+bar_width+5,y+12,60,13,Qt.AlignmentFlag.AlignVCenter,f"{el:.1f}°")
                color="#32d597" if status=="已连接" else "#ffd45a" if status=="等待切换" else "#ff7489" if status not in ("已释放",) else "#90aabd"
                p.setBrush(QColor(color));p.setPen(Qt.PenStyle.NoPen);p.drawEllipse(width-180,y+8,8,8)
                p.setPen(QColor(color));p.drawText(width-165,y,155,24,Qt.AlignmentFlag.AlignVCenter,status)
        finally:
            p.end()


class PlanningResourceWidget(QWidget):
    """Fast-loop execution, including actual resources, links and routes."""
    def __init__(self):
        super().__init__();layout=QVBoxLayout(self);layout.setContentsMargins(12,48,12,12);layout.setSpacing(8)
        self.gateway_scope=GatewayScopeTabs();self.gateway_scope.currentChanged.connect(lambda _index:self._render(True,False))
        self.latest_data=None;self.station_names=[];self.frame_history=[]
        self._last_slot_plan_id=None;self._last_slot_links={};self._handover_rows=[];self._handover_summary_prefix="";self._handover_unassignable=0
        self.summary=QLabel("等待调度执行结果");self.summary.setObjectName("planningKpi");self.summary.setWordWrap(True);layout.addWidget(self.summary)
        layout.addWidget(_gateway_scope_row(self.gateway_scope))
        self.history=QTableWidget(0,10);self.history.setHorizontalHeaderLabels(["时刻","落地需求 Gb/s","实际送达 Gb/s","未送达 Gb/s","业务送达率","P95时延 ms","有效馈电链路","本帧连接变动","调度结果","未送达原因"])
        self.deployment=QTableWidget(0,6);self.deployment.setHorizontalHeaderLabels(["信关站","可见卫星","天线占用","规划信道","建议天线","连接状态"])
        self.links=QTableWidget(0,9);self.links.setHorizontalHeaderLabels(["信关站","馈电卫星","仰角","雨衰 dB","Es/N0 dB","可用容量 Gb/s","已用容量 Gb/s","剩余容量 Gb/s","执行状态"])
        self.routes=QTableWidget(0,7);self.routes.setHorizontalHeaderLabels(["业务卫星","馈电卫星","ISL跳数","路径距离 km","业务 Gb/s","传播时延 ms","路径状态"])
        self.handover=HandoverGraph()
        self.handover_summary=QLabel("等待逐时隙规划")
        for table in (self.history,self.deployment,self.links,self.routes):PlanningResultsWidget._style_table(table)
        self.execution_tabs=QTabWidget();self.execution_tabs.setDocumentMode(True);self.execution_tabs.setObjectName("planningResultTabs")
        for title,table in (("执行时序",self.history),("信关站资源",self.deployment),("馈电链路",self.links)):
            page=QWidget();page_layout=QVBoxLayout(page);page_layout.setContentsMargins(8,8,8,8);page_layout.setSpacing(6);page_layout.addWidget(table,1);self.execution_tabs.addTab(page,title)
        handover_page=QWidget();handover_layout=QVBoxLayout(handover_page)
        handover_scroll=QScrollArea();handover_scroll.setWidgetResizable(True);handover_scroll.setWidget(self.handover)
        handover_layout.addWidget(handover_scroll,1)
        self.execution_tabs.addTab(handover_page,"切星连续性")
        layout.addWidget(self.execution_tabs,1)
        path_note=QLabel("ISL路径用于内部可达性与业务交付校核；在地图点击卫星可查看对应路径。")
        path_note.setStyleSheet("color:#8fb8c8;background:#081d2a;border-left:3px solid #28dfff;padding:7px 9px");layout.addWidget(path_note)
        self.routes.hide()
    def update_frame(self,data,station_names,render=True):
        self.latest_data=data;self.station_names=list(station_names);_sync_gateway_scope(self.gateway_scope,self.station_names)
        self._update_handover(data,refresh=render)
        added=not self.frame_history or self.frame_history[-1][0].get("index")!=data.get("index")
        if added:
            self.frame_history.append((_result_history_snapshot(data),list(station_names)));self.frame_history=self.frame_history[-500:]
        if render:self._render(False,added)

    def _update_handover(self,data,refresh=True):
        planning=data.get("planning") or {};plan=planning.get("active_plan") or {}
        plan_id=plan.get("id")
        if not plan_id:return
        if plan_id==self._last_slot_plan_id:
            if refresh:self._refresh_handover_actual(data)
            return
        current={(int(row["gateway"]),int(row.get("antenna_id",-1))):row
                 for row in plan.get("links",[]) if int(row.get("antenna_id",-1))>=0}
        old=self._last_slot_links
        self._last_slot_plan_id=plan_id;self._last_slot_links=current
        if not current and not old:return
        actual={(int(row["gateway"]),int(row["satellite"]))
                for row in (planning.get("active_evaluation") or {}).get("active_links",[])}
        keys=sorted(set(current)|set(old));self._handover_rows=[]
        changed=0;largest_az=0.;largest_el=0.;missing=0
        for gateway,antenna_id in keys:
            before=old.get((gateway,antenna_id));after=current.get((gateway,antenna_id))
            old_sat=int(before["satellite"]) if before else None
            new_sat=int(after["satellite"]) if after else None
            if old_sat==new_sat and before is not None:continue
            changed+=int(before is not None and after is not None)
            az_change=after.get("azimuth_change_deg") if after else None
            el_change=after.get("elevation_change_deg") if after else None
            if az_change is not None:largest_az=max(largest_az,float(az_change))
            if el_change is not None:largest_el=max(largest_el,float(el_change))
            established=after is not None and (gateway,new_sat) in actual
            missing+=int(after is not None and not established)
            name=self.station_names[gateway] if gateway<len(self.station_names) else f"GW-{gateway+1:02d}"
            self._handover_rows.append({"gateway":gateway,"antenna":antenna_id,"station":name,
                "satellite":new_sat,"old":f"SAT-{old_sat+1:05d}" if old_sat is not None else "—",
                "new":f"SAT-{new_sat+1:05d}" if new_sat is not None else "—",
                "az":float(az_change) if az_change is not None else None,
                "el":float(el_change) if el_change is not None else None,
                "status":"已连接" if established else "未建立" if after else "已释放"})
        limit=float(plan.get("pointing_limit_deg",0))
        self._handover_unassignable=int(plan.get("unassignable_link_count",0))
        angle_rule=f" / 额外上限 {limit:g}°" if limit>0 else "（按设备能力校核）"
        self._handover_summary_prefix=f"切星 {changed} 次　最大方位轴变化 {largest_az:.1f}° / 俯仰轴变化 {largest_el:.1f}°　天线不可匹配 {plan.get('unassignable_link_count',0)} 条"
        if refresh:self._refresh_handover_actual(data)

    def _refresh_handover_actual(self,data):
        actual={(int(row["gateway"]),int(row["satellite"]))
                for row in ((data.get("planning") or {}).get("active_evaluation") or {}).get("active_links",[])}
        states={(int(row["gateway"]),int(row["satellite"])):str(row.get("status",""))
                for row in ((data.get("planning") or {}).get("active_evaluation") or {}).get("link_states",[])}
        counts={"等待切换":0,"切星捕获中":0,"不可用":0}
        for row in self._handover_rows:
            gateway=row["gateway"];satellite=row["satellite"]
            if satellite is None:status="已释放"
            elif (gateway,satellite) in actual:status="已连接"
            else:
                reason=states.get((gateway,satellite),"")
                status=reason if reason in ("等待切换","切星捕获中") else (reason or "不可用")
                counts[status if status in counts else "不可用"]+=1
            row["status"]=status
        gateway_filter=self.gateway_scope.currentData()
        self.handover.set_rows([row for row in self._handover_rows
            if gateway_filter is None or row["gateway"]==gateway_filter])
        self.handover_summary.setText(f"t={data.get('time_s',0):g}s　{self._handover_summary_prefix}　等待切换 {counts['等待切换']} 条，捕获中 {counts['切星捕获中']} 条，不可用 {counts['不可用']} 条")
        self.handover_summary.setStyleSheet("color:#ffcc87;font-weight:700" if counts['不可用'] or self._handover_unassignable else "color:#79e8b2;font-weight:700")
    def _render(self,rebuild_history=False,append_history=False):
        if not self.latest_data:return
        data=self.latest_data;station_names=self.station_names;gid=self.gateway_scope.currentData();scope="全网" if gid is None else _gateway_name(station_names,gid)
        self.handover.set_rows([row for row in self._handover_rows if gid is None or row["gateway"]==gid])
        self.history.horizontalHeaderItem(1).setText("落地需求 Gb/s" if gid is None else "规划分配 Gb/s")
        self.history.horizontalHeaderItem(2).setText("实际送达 Gb/s" if gid is None else "实际承载 Gb/s")
        self.history.horizontalHeaderItem(3).setText("未送达 Gb/s" if gid is None else "未送达（不适用）")
        self.history.horizontalHeaderItem(4).setText("业务送达率" if gid is None else "送达率（不适用）")
        self.history.horizontalHeaderItem(7).setText("本帧连接变动" if gid is None else "当前非规划链路")
        planning=data.get("planning") or {};active=planning.get("active_evaluation") or {};deployment=planning.get("gateway_deployment") or {}
        metrics=_station_metrics(data,gid);delivered=float(planning.get("delivered_gbps",0)) if gid is None else metrics["scheduled"]
        unserved=float(active.get("unserved_gbps",0)) if gid is None else max(0,metrics["demand"]-delivered)
        route_ratio=float(active.get("route_available_ratio",0)) if gid is None else metrics["route_ratio"]
        demand=float((planning.get("decision_context") or {}).get("traffic_demand_gbps",0)) if gid is None else float(metrics["demand"])
        reason=_delivery_gap_reason(active,demand,delivered,route_ratio)
        hop_stats=(active if gid is None and "hop_route_counts" in active else _hop_statistics(metrics["actual_routes"]))
        hop_line=(f"ISL跳数：业务加权平均 {metrics['weighted_hops']:.2f}　业务P95 {hop_stats['p95_business_hops']}　"
                  f"最大 {hop_stats['maximum_business_hops']}　≥10跳业务 {100*(hop_stats['hop_traffic_share']['10-19']+hop_stats['hop_traffic_share']['20+']):.2f}%")
        if gid is None:
            context=planning.get("decision_context") or {}
            if "p95_adjusted_route_count" in context:
                hop_line+=f"　P95外本帧调整 {int(context['p95_adjusted_route_count'])} 条 / {float(context.get('p95_adjusted_gbps',0)):.3f} Gb/s"
        self.summary.setText(f"{scope} · t={data['time_s']:.2f}s　需求 {demand:.3f} Gb/s　送达 {delivered:.3f} Gb/s　未送达 {max(0,demand-delivered):.3f} Gb/s　送达率 {100*delivered/max(demand,1e-12):.1f}%\n调度结果：{planning.get('action','等待调度')}　主要原因：{reason}\n时延：加权平均 {metrics['average_delay_ms']:.3f} ms　P95 {metrics['p95_delay_ms']:.3f} ms　最大 {metrics['maximum_delay_ms']:.3f} ms　有效馈电链路 {len(metrics['actual'])}/{len(metrics['planned'])}\n{hop_line}")
        if gid is None:
            shell_status=(planning.get("decision_context") or {}).get("shell_status",[])
            if shell_status:
                shell_lines=[f"{row['name']}：馈电星 {row['feeder_count']}，需求/送达 {row['demand_gbps']:.3f}/{row['delivered_gbps']:.3f} Gb/s（{100*row['delivered_gbps']/row['demand_gbps'] if row['demand_gbps']>0 else 100:.1f}%），容量 {row['capacity_gbps']:.3f} Gb/s，跳数 {row['weighted_hops']:.2f} / P95 {row['p95_hops']}" for row in shell_status]
                self.summary.setText(self.summary.text()+"\n"+"\n".join(shell_lines))
        if gid is not None:
            self.summary.setText(
                f"{scope} · t={data['time_s']:.2f}s　规划分配 {demand:.3f} Gb/s　实际承载 {delivered:.3f} Gb/s　"
                f"可用馈电容量 {metrics['capacity']:.3f} Gb/s\n"
                f"站点承担的业务可随实时路由变化，规划分配量不是该站的固定需求。\n"
                f"路径时延：加权平均 {metrics['average_delay_ms']:.3f} ms　P95 {metrics['p95_delay_ms']:.3f} ms　"
                f"有效馈电链路 {len(metrics['actual'])}/{len(metrics['planned'])}\n{hop_line}")
        if rebuild_history:self.history.setRowCount(0)
        history=self.frame_history if rebuild_history else ([self.frame_history[-1]] if append_history and self.frame_history else [])
        for event,_names in history:
            ep=event.get("planning") or {};ea=ep.get("active_evaluation") or {};em=_station_metrics(event,gid)
            ed=float(ep.get("delivered_gbps",0)) if gid is None else em["scheduled"]
            current_demand=float((ep.get("decision_context") or {}).get("traffic_demand_gbps",0)) if gid is None else float(em["demand"])
            eu=max(0,current_demand-ed)
            er=float(ea.get("route_available_ratio",0)) if gid is None else em["route_ratio"]
            planned_pairs={(int(x["gateway"]),int(x["satellite"])) for x in em["planned"]}
            switch_value=int(ep.get("connection_change_count",0)) if gid is None else sum(
                (int(x["gateway"]),int(x["satellite"])) not in planned_pairs for x in em["actual"])
            service_ratio=ed/max(current_demand,1e-12)
            reason=_delivery_gap_reason(ea,current_demand,ed,er) if gid is None else "站点承载量随路由分配变化"
            PlanningResultsWidget._fill(self.history,self.history.rowCount(),[f"{event['time_s']:.2f}s",f"{current_demand:.3f}",f"{ed:.3f}",f"{eu:.3f}" if gid is None else "—",f"{100*service_ratio:.1f}%" if gid is None else "—",f"{em['p95_delay_ms']:.3f}",len(em["actual"]),switch_value,ep.get("action","--"),reason])
        while self.history.rowCount()>500:self.history.removeRow(0)
        self.deployment.setRowCount(0)
        rows=deployment.get("stations",[]);rows=rows if gid is None else [x for x in rows if int(x.get("gateway",-1))==gid]
        for i,row in enumerate(rows):
            PlanningResultsWidget._fill(self.deployment,i,[row["name"],row["visible_satellites"],f"{row['used_channels']}/{row['planned_channels']}",row["planned_channels"],row["recommended_antennas"],"满足" if row["minimum_connection_satisfied"] else "无连接"])
        self.links.setRowCount(0)
        actual_by_pair={(int(x["gateway"]),int(x["satellite"])):x for x in metrics["actual"]}
        states_by_pair={(int(x["gateway"]),int(x["satellite"])):x for x in active.get("link_states",[])}
        for i,planned_link in enumerate(metrics["planned"]):
            pair=(int(planned_link["gateway"]),int(planned_link["satellite"]))
            x=actual_by_pair.get(pair) or {};state=states_by_pair.get(pair) or {}
            gateway,satellite=pair;name=station_names[gateway] if gateway<len(station_names) else f"GW-{gateway+1:02d}"
            rate=float(x.get("rate_gbps",0));used=float(x.get("scheduled_gbps",0));elevation=state.get("elevation_deg")
            PlanningResultsWidget._fill(self.links,i,[name,f"SAT-{satellite+1:05d}",f"{float(elevation):.2f}°" if elevation is not None else "—",
                f"{float(x.get('rain_actual_db',state.get('rain_attenuation_db',0))):.2f}" if elevation is not None else "—",
                f"{float(x.get('snr_db',0)):.2f}" if rate>0 else "—",f"{rate:.3f}",f"{used:.3f}",f"{max(0.,rate-used):.3f}",state.get("status","状态未知")])
    def clear(self):
        for table in (self.history,self.deployment,self.links,self.routes):table.setRowCount(0)
        self.handover.set_rows([])
        self.summary.setText("等待调度执行结果")
        self.handover_summary.setText("等待逐时隙规划")
        self._last_slot_plan_id=None;self._last_slot_links={};self._handover_rows=[];self._handover_summary_prefix="";self._handover_unassignable=0
        self.latest_data=None;self.frame_history=[]


class PlanningEvaluationWidget(QWidget):
    """Explain whether planning met demand and which input condition constrained it."""
    def __init__(self):
        super().__init__();layout=QVBoxLayout(self);layout.setContentsMargins(12,48,12,12);layout.setSpacing(8)
        self.gateway_scope=GatewayScopeTabs();self.gateway_scope.currentChanged.connect(lambda _index:self._render(True,False))
        self.latest_data=None;self.station_names=[];self.frame_history=[]
        layout.addWidget(_gateway_scope_row(self.gateway_scope))
        self.result_splitter=QSplitter(Qt.Orientation.Vertical);self.result_splitter.setObjectName("planningResultSplitter")
        chart_page=QTabWidget()
        traffic_page=QWidget();chart_layout=QVBoxLayout(traffic_page);chart_layout.setContentsMargins(0,0,0,0)
        self.business_page=QGroupBox("业务送达与容量（Gb/s）");business_layout=QVBoxLayout(self.business_page);self.chart=ResultTrendChart("business");business_layout.addWidget(self.chart,1)
        self.delay_page=QGroupBox("传播时延（ms）");delay_layout=QVBoxLayout(self.delay_page);self.delay_chart=ResultTrendChart("delay");delay_layout.addWidget(self.delay_chart,1)
        chart_layout.addWidget(self.business_page,1);chart_layout.addWidget(self.delay_page,1)
        priority_page=QWidget();priority_layout=QVBoxLayout(priority_page);priority_layout.setContentsMargins(0,0,0,0)
        self.priority_business_page=QGroupBox("重点区域业务送达（Gb/s）");priority_business_layout=QVBoxLayout(self.priority_business_page);self.priority_business_chart=ResultTrendChart("priority_business");priority_business_layout.addWidget(self.priority_business_chart,1)
        self.priority_delay_page=QGroupBox("重点区域业务平均时延（ms）");priority_delay_layout=QVBoxLayout(self.priority_delay_page);self.priority_delay_chart=ResultTrendChart("priority_delay");priority_delay_layout.addWidget(self.priority_delay_chart,1)
        priority_layout.addWidget(self.priority_business_page,1);priority_layout.addWidget(self.priority_delay_page,1)
        self.priority_region_table=QTableWidget(0,5)
        self.priority_region_table.setHorizontalHeaderLabels(["重点区域","需求 Gb/s","总送达 Gb/s","总送达率","平均时延 ms"])
        PlanningResultsWidget._style_table(self.priority_region_table)
        priority_layout.addWidget(self.priority_region_table,1)
        weather_page=QWidget();weather_layout=QVBoxLayout(weather_page);weather_layout.setContentsMargins(0,0,0,0)
        self.rain_rate_page=QGroupBox("雨强（当前有效馈电链路，mm/h）");rain_rate_layout=QVBoxLayout(self.rain_rate_page);self.rain_rate_chart=ResultTrendChart("rain_rate");rain_rate_layout.addWidget(self.rain_rate_chart,1)
        self.rain_fade_page=QGroupBox("实际雨衰（当前有效馈电链路，dB）");rain_fade_layout=QVBoxLayout(self.rain_fade_page);self.rain_fade_chart=ResultTrendChart("rain_fade");rain_fade_layout.addWidget(self.rain_fade_chart,1)
        weather_layout.addWidget(self.rain_rate_page,1);weather_layout.addWidget(self.rain_fade_page,1)
        # Keep chart minimum heights inside a scrollable viewport so hidden
        # evaluation tabs cannot force the main window past the screen height.
        for page,title in ((traffic_page,"业务与时延"),(priority_page,"重点区域业务情况"),(weather_page,"雨场与雨衰")):
            scroll=QScrollArea();scroll.setObjectName("evaluationChartScroll")
            scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidget(page)
            index=chart_page.addTab(scroll,title)
            if page is priority_page:self.priority_tab_index=index
        self.chart_tabs=chart_page;chart_page.setTabVisible(self.priority_tab_index,False)
        event_page=QGroupBox("关键变化与影响");event_layout=QVBoxLayout(event_page);event_layout.setContentsMargins(8,8,8,8)
        self.events=QTableWidget(0,6);self.events.setHorizontalHeaderLabels(["时刻","影响来源","输入状态","规划/调度响应","结果影响","结论"]);PlanningResultsWidget._style_table(self.events);event_layout.addWidget(self.events,1)
        self.result_splitter.addWidget(chart_page);self.result_splitter.addWidget(event_page);self.result_splitter.setStretchFactor(0,3);self.result_splitter.setStretchFactor(1,2);self.result_splitter.setSizes([520,280]);layout.addWidget(self.result_splitter,1)
    def save_charts_image(self,path):
        self.chart.hover_index=None;self.delay_chart.hover_index=None
        images=[self.business_page.grab(),self.delay_page.grab()]
        combined=QPixmap(max(image.width() for image in images),sum(image.height() for image in images)+8)
        combined.fill(QColor("#071825"));painter=QPainter(combined)
        painter.drawPixmap(0,0,images[0]);painter.drawPixmap(0,images[0].height()+8,images[1]);painter.end()
        return combined.save(str(path),"PNG")
    def update_frame(self,data,_station_names,render=True):
        self.latest_data=data;self.station_names=list(_station_names);_sync_gateway_scope(self.gateway_scope,self.station_names)
        added=not self.frame_history or self.frame_history[-1].get("index")!=data.get("index")
        if added:
            self.frame_history.append(_result_history_snapshot(data));self.frame_history=self.frame_history[-600:]
        if float(((data.get("planning") or {}).get("decision_context") or {}).get("priority_demand_gbps",0))>0:
            self.chart_tabs.setTabVisible(self.priority_tab_index,True)
        if render:self._render(False,added)
    def _render(self,rebuild_history=False,append_history=False):
        if not self.latest_data:return
        data=self.latest_data;gid=self.gateway_scope.currentData();scope="全网" if gid is None else _gateway_name(self.station_names,gid)
        planning=data.get("planning") or {};active=planning.get("active_evaluation") or {};plan=planning.get("active_plan") or {};context=planning.get("decision_context") or {}
        if gid is None:
            access=float(context.get("access_traffic_gbps",0))
            self.business_page.setTitle(f"业务送达与容量（Gb/s）· 当前接入业务 {access:.2f} Gb/s · 落地比例 {100*float(context.get('landing_ratio',0)):.0f}%")
        else:self.business_page.setTitle("业务送达与容量（Gb/s）")
        self.priority_region_table.setRowCount(0)
        for name,region in (context.get("priority_region_status") or {}).items():
            demand=float(region.get("demand_gbps",0))
            PlanningResultsWidget._fill(self.priority_region_table,self.priority_region_table.rowCount(),[
                name,f"{demand:.3f}",f"{float(region.get('total_delivered_gbps',0)):.3f}",
                f"{100*float(region.get('total_delivered_gbps',0))/demand:.1f}%" if demand else "—",
                f"{float(region['average_delay_ms']):.3f}" if float(region.get('total_delivered_gbps',0))>0 and 'average_delay_ms' in region else "—"])
        metrics=_station_metrics(data,gid)
        self.rain_rate_chart.kind="rain_rate_station" if gid is not None else "rain_rate"
        self.rain_rate_page.setTitle("站点雨强（mm/h）" if gid is not None else "各站雨强（当前有有效馈电链路的站点，mm/h）")
        demand=float(context.get("traffic_demand_gbps",plan.get("total_demand_gbps",0))) if gid is None else metrics["demand"]
        delivered=float(planning.get("delivered_gbps",0)) if gid is None else metrics["scheduled"]
        service=delivered/max(demand,1e-12) if demand else (1.0 if metrics["actual"] else 0.0)
        cap=float(active.get("capacity_achievement_ratio",0)) if gid is None else metrics["capacity_ratio"]
        route=float(active.get("route_available_ratio",0)) if gid is None else metrics["route_ratio"]
        unserved=max(0,demand-delivered)
        if gid is not None and not metrics["planned"]:source="该站本轮未分配规划链路"
        elif gid is not None and not metrics["actual"]:source="该站规划链路当前不可用"
        elif gid is not None and metrics["rain_max"]>=3:source="该站雨衰与星地链路容量"
        else:source=context.get("constraint_source") or "无显著约束"
        if gid is not None:
            state=f"规划链路 {len(metrics['planned'])} 条，实际链路 {len(metrics['actual'])} 条，最大雨衰 {metrics['rain_max']:.2f} dB"
            impact=f"经该站承载 {delivered:.3f} Gb/s，未承载 {unserved:.3f} Gb/s"
        elif route<.999:state=f"ISL {context.get('isl_count',0)} 条，可用路径 {route*100:.1f}%";impact="部分业务路径中断"
        elif cap<.999:state=f"GSL候选 {context.get('gsl_candidate_count',0)} 条，容量达成 {cap*100:.1f}%";impact="可用容量低于计划"
        elif unserved>.001:state=f"{context.get('traffic_satellite_count',0)} 颗卫星汇聚 {demand:.3f} Gb/s";impact=f"未服务 {unserved:.3f} Gb/s"
        else:state=f"ISL {context.get('isl_count',0)} 条，GSL候选 {context.get('gsl_candidate_count',0)} 条";impact="无显著约束"
        conclusion="满足" if service>=.99 else ("基本满足" if service>=.9 else "需优化")
        if rebuild_history:
            self.chart.clear();self.delay_chart.clear();self.priority_business_chart.clear();self.priority_delay_chart.clear();self.rain_rate_chart.clear();self.rain_fade_chart.clear();self.events.setRowCount(0)
        history=self.frame_history if rebuild_history else ([self.frame_history[-1]] if append_history and self.frame_history else [])
        for event in history:
            ep=event.get("planning") or {};em=_station_metrics(event,gid);event_active=ep.get("active_evaluation") or {};event_context=ep.get("decision_context") or {}
            event_demand=float(event_context.get("traffic_demand_gbps",0)) if gid is None else float(em["demand"]);event_delivered=float(ep.get("delivered_gbps",0)) if gid is None else float(em["scheduled"])
            self.chart.append_values(event["time_s"],event_demand,event_delivered,em["capacity"]);self.delay_chart.append_values(event["time_s"],em["average_delay_ms"],em["p95_delay_ms"])
            priority_demand=max(0.,float(event_context.get("priority_demand_gbps",0)))
            priority_total=min(priority_demand,max(0.,float(event_context.get("priority_total_delivered_gbps",event_context.get("priority_delivered_gbps",0)))))
            self.priority_business_chart.append_values(event["time_s"],priority_demand,priority_total)
            region_status=(event_context.get("priority_region_status") or {}).values()
            delay_weight=sum(float(region.get("total_delivered_gbps",0)) for region in region_status if "average_delay_ms" in region)
            weighted_delay=sum(float(region.get("total_delivered_gbps",0))*float(region.get("average_delay_ms",0))
                               for region in (event_context.get("priority_region_status") or {}).values() if "average_delay_ms" in region)
            self.priority_delay_chart.append_values(event["time_s"],weighted_delay/delay_weight if delay_weight else math.nan)
            station_rates={int(link["gateway"]):max(0.,float(link["rain_rate_mmh"]))
                           for link in em["actual"] if link.get("rain_rate_mmh") is not None}
            rain_rates=list(station_rates.values())
            rain_fades=[max(0.,float(link["rain_actual_db"])) for link in em["actual"] if link.get("rain_actual_db") is not None]
            if gid is None:
                self.rain_rate_chart.append_values(event["time_s"],
                    sum(rain_rates)/len(rain_rates) if rain_rates else None,
                    max(rain_rates) if rain_rates else None,min(rain_rates) if rain_rates else None)
            else:
                self.rain_rate_chart.append_values(event["time_s"],rain_rates[0] if rain_rates else None)
            self.rain_fade_chart.append_values(event["time_s"],
                sum(rain_fades)/len(rain_fades) if rain_fades else None,
                max(rain_fades) if rain_fades else None,min(rain_fades) if rain_fades else None)
            event_service=event_delivered/max(event_demand,1e-12) if event_demand else 0.;event_route=float(event_active.get("route_available_ratio",0)) if gid is None else float(em["route_ratio"])
            if ep.get("planning_event") or bool(em["actual"])!=bool(em["planned"]) or em["rain_max"]>=3 or event_service<.99 or event_route<.999 or int(ep.get("connection_change_count",0))>0:
                esource=(ep.get("decision_context") or {}).get("constraint_source","无显著约束") if gid is None else ("雨衰影响" if em["rain_max"]>=3 else ("规划链路失效" if em["planned"] and not em["actual"] else "规划/调度更新"))
                einput=f"规划 {len(em['planned'])} 条，实际 {len(em['actual'])} 条，雨衰最大 {em['rain_max']:.2f} dB"
                event_reason=_delivery_gap_reason(event_active,event_demand,event_delivered,event_route)
                eimpact=f"需求 {event_demand:.3f}，送达 {event_delivered:.3f}，缺口 {max(0,event_demand-event_delivered):.3f} Gb/s；{event_reason}；P95 {em['p95_delay_ms']:.3f} ms"
                PlanningResultsWidget._fill(self.events,self.events.rowCount(),[f"{event['time_s']:.2f}s",esource,einput,ep.get("action","--"),eimpact,"正常" if event_service>=.99 and event_route>=.99 else "需关注"])
        while self.events.rowCount()>300:self.events.removeRow(0)
    def clear(self):
        self.chart.clear();self.delay_chart.clear();self.priority_business_chart.clear();self.priority_delay_chart.clear();self.rain_rate_chart.clear();self.rain_fade_chart.clear();self.events.setRowCount(0)
        self.chart_tabs.setTabVisible(self.priority_tab_index,False)
        self.latest_data=None;self.frame_history=[]


PRESET_STATIONS = {
    "北京": (39.9075, 116.39723), "上海": (31.22222, 121.45806),
    "广州": (23.125457, 113.257374), "成都": (30.66667, 104.06667),
    "西安": (34.289413, 108.940242), "乌鲁木齐": (43.8256, 87.6168),
    "三亚": (18.2528, 109.5119), "拉萨": (29.652, 91.1721),
    "佳木斯": (46.8, 130.3), "喀什": (39.5, 76.0),
}
PRESET_STATION_ALTITUDES_M={"拉萨":3650.}

# Coarse, dependency-free continental outlines used only by the built-in
# demonstration grid. Imported WorldPop/H3 data remains the accurate option.
DEMO_LAND_POLYGONS = (
    ((-168, 72), (-150, 60), (-135, 55), (-125, 48), (-117, 32), (-105, 20),
     (-90, 18), (-82, 25), (-75, 40), (-60, 48), (-55, 60), (-80, 72), (-120, 75)),
    ((-81, 12), (-70, 10), (-50, 5), (-35, -5), (-40, -25), (-55, -55),
     (-72, -50), (-80, -20)),
    ((-18, 36), (5, 37), (32, 31), (50, 12), (42, -12), (32, -35),
     (15, -35), (0, -25), (-12, 5)),
    ((-10, 36), (10, 55), (35, 70), (70, 75), (120, 72), (170, 62),
     (165, 48), (145, 42), (130, 30), (120, 20), (105, 5), (95, 8),
     (80, 22), (65, 25), (45, 38), (28, 42), (12, 42)),
    ((112, -10), (154, -10), (154, -40), (135, -44), (115, -35)),
    ((-73, 60), (-15, 60), (-20, 83), (-55, 84)),
)

# A lightweight mainland/nearby-island outline used to decide whether a
# traffic cell receives the China or outside-China demand coefficient.  It is
# intentionally independent of optional GIS packages so saved scenarios can
# be replayed on every installation.
CHINA_TRAFFIC_POLYGON = (
    (73.5, 39.5), (79.0, 49.0), (87.0, 49.2), (96.0, 42.5),
    (107.0, 42.5), (119.5, 53.6), (134.8, 48.3), (131.0, 42.0),
    (124.0, 39.0), (122.0, 30.0), (121.0, 22.0), (114.0, 21.0),
    (108.0, 18.0), (101.0, 21.0), (97.0, 28.0), (91.0, 27.0),
    (85.0, 29.0), (79.0, 32.0), (73.5, 39.5),
)


def _point_in_polygon(lon: float, lat: float, polygon) -> bool:
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        if ((y1 > lat) != (y2 > lat)) and (
                lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1):
            inside = not inside
        previous = current
    return inside


def is_demo_land(lat: float, lon: float) -> bool:
    return any(_point_in_polygon(lon, lat, polygon)
               for polygon in DEMO_LAND_POLYGONS)


def is_china_traffic_cell(lat: float, lon: float) -> bool:
    return _point_in_polygon(lon, lat, CHINA_TRAFFIC_POLYGON)


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e2 = 2 * EARTH_FLATTENING - EARTH_FLATTENING**2
    sin_lat = math.sin(lat)
    n = EARTH_RADIUS_M / math.sqrt(1 - e2 * sin_lat * sin_lat)
    return ((n + alt_m) * math.cos(lat) * math.cos(lon),
            (n + alt_m) * math.cos(lat) * math.sin(lon),
            (n * (1 - e2) + alt_m) * sin_lat)


def parse_tle_epoch(line1: str) -> datetime:
    year = int(line1[18:20]); year += 2000 if year < 57 else 1900
    day = float(line1[20:32])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)


def greenwich_sidereal_angle(utc_time: datetime) -> float:
    """Greenwich mean sidereal angle in radians for ECI-to-ECEF rotation."""
    if utc_time.tzinfo is None:
        utc_time=utc_time.replace(tzinfo=timezone.utc)
    timestamp=utc_time.astimezone(timezone.utc).timestamp()
    julian_date=timestamp/86400.0+2440587.5
    centuries=(julian_date-2451545.0)/36525.0
    degrees=(280.46061837+360.98564736629*(julian_date-2451545.0)
             +0.000387933*centuries*centuries-centuries**3/38710000.0)
    return math.radians(degrees%360.0)


def read_tle_records(path: Path):
    lines = [line.rstrip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    header_planes = header_per_plane = None
    if lines and len(lines[0].split()) == 2 and all(x.isdigit() for x in lines[0].split()):
        header_planes, header_per_plane = map(int, lines.pop(0).split())
        if header_planes <= 0 or header_per_plane <= 0:
            raise ValueError("TLE轨道面数和每面卫星数必须为正整数")
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name, line1, line2 = f"SAT-{len(blocks)}", lines[i], lines[i + 1]; i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name, line1, line2 = lines[i], lines[i + 1], lines[i + 2]; i += 3
        else:
            raise ValueError(f"无法识别TLE第 {i + 1} 行附近的格式")
        if len(line1) != 69 or len(line2) != 69 or _tle_checksum(line1[:68]) != line1[68] or _tle_checksum(line2[:68]) != line2[68]:
            raise ValueError(f"TLE第 {len(blocks) + 1} 颗卫星的行长度或校验位错误")
        if line1[2:7] != line2[2:7]:
            raise ValueError(f"TLE第 {len(blocks) + 1} 颗卫星的两行编号不一致")
        blocks.append((name, line1, line2))
    if not blocks:
        raise ValueError("TLE文件中没有卫星")
    if header_planes and len(blocks) != header_planes * header_per_plane:
        raise ValueError("TLE文件轨道面头信息与实际卫星数量不一致")
    return blocks, header_planes, header_per_plane


def read_tle_file(path: Path):
    blocks, header_planes, header_per_plane = read_tle_records(path)
    epoch = parse_tle_epoch(blocks[0][1])
    satellites = [ephem.readtle(name, l1, l2) for name, l1, l2 in blocks]
    return satellites, epoch, header_planes, header_per_plane


def _tle_checksum(line):
    return str(sum(int(char) if char.isdigit() else (1 if char=="-" else 0) for char in line)%10)


def _tle_with_number(record,number):
    name,line1,line2=record
    line1=line1[:2]+f"{number:05d}"+line1[7:68]
    line2=line2[:2]+f"{number:05d}"+line2[7:68]
    return name,line1+_tle_checksum(line1),line2+_tle_checksum(line2)


def _tle_epoch_field(epoch):
    instant=epoch.astimezone(timezone.utc)
    if not 1957<=instant.year<=2056:
        raise ValueError("TLE 两位数年份仅支持 1957—2056 年的仿真起始时间")
    day=1+(instant-datetime(instant.year,1,1,tzinfo=timezone.utc)).total_seconds()/86400.
    return f"{instant.year%100:02d}{day:012.8f}"


def _tle_with_epoch(record,epoch):
    name,line1,line2=record
    line1=line1[:18]+_tle_epoch_field(epoch)+line1[32:68]
    return name,line1+_tle_checksum(line1),line2


def _analytic_tle_record(name,number,inclination_deg,raan_deg,phase_deg,mean_motion,epoch):
    line1=f"1 {number:05d}U 00000ABC {_tle_epoch_field(epoch)}  .00000000  00000-0  00000+0 0    0"
    line2=f"2 {number:05d} {inclination_deg:8.4f} {raan_deg%360:8.4f} 0000001 {0.:8.4f} {phase_deg%360:8.4f} {mean_motion:11.8f}    0"
    return name,line1+_tle_checksum(line1),line2+_tle_checksum(line2)


def make_candidates(planes: int, per_plane: int, isl_pattern: str,
                    seam_enabled: bool, seam_after_plane: int):
    edges, seam_edges = [], []
    for plane in range(planes):
        start = plane * per_plane
        for j in range(per_plane):
            edges.append((start + j, start + (j + 1) % per_plane, 0))
    for plane in range(planes):
        next_plane = (plane + 1) % planes
        for j in range(per_plane):
            if isl_pattern == "3isl_brick" and (plane + j) % 2 != 0:
                continue
            edge = (plane * per_plane + j, next_plane * per_plane + j, 1)
            if seam_enabled and plane == seam_after_plane:
                seam_edges.append(edge)
            else:
                edges.append(edge)
    return edges, seam_edges


def line_clear_of_earth(a, b):
    ax, ay, az = a; dx, dy, dz = b[0] - ax, b[1] - ay, b[2] - az
    dd = dx * dx + dy * dy + dz * dz
    if dd == 0:
        return False
    q = max(0.0, min(1.0, -(ax * dx + ay * dy + az * dz) / dd))
    x, y, z = ax + q * dx, ay + q * dy, az + q * dz
    return x * x + y * y + z * z > EARTH_RADIUS_M**2

def compute_gsl_rows(xyz,stations,min_elevation_deg,max_gsl_km):
    started=time.perf_counter()
    import numpy as np
    rows=[];coordinates=np.asarray(xyz);max_distance=max_gsl_km*1000
    for gid,gs in enumerate(stations):
        lat,lon=math.radians(gs["lat"]),math.radians(gs["lon"]);ground=np.asarray(geodetic_to_ecef(gs["lat"],gs["lon"],gs.get("alt",0.0)));up=np.asarray((math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)));offsets=coordinates-ground;distances=np.linalg.norm(offsets,axis=1);elevations=np.degrees(np.arcsin(np.clip((offsets@up)/np.maximum(distances,1.0),-1.0,1.0)));visible=elevations>=min_elevation_deg
        if max_distance>0:visible&=distances<=max_distance
        rows.extend([gid,int(sid),round(float(elevations[sid]),2)] for sid in np.flatnonzero(visible))
    return rows,round((time.perf_counter()-started)*1000,1)

def compute_traffic_rows(traffic_model,traffic_cells,positions,min_elevation_deg,frame_time):
    started=time.perf_counter()
    if traffic_model is None:return [],[],0.0
    visibility=calculate_visibility(traffic_cells,positions,min_elevation_deg);result=traffic_model.run_frame(frame_time,visibility);cell_by_id={cell.cell_id:cell for cell in traffic_cells}
    rows=[[item.cell_id,cell_by_id[item.cell_id].latitude_deg,cell_by_id[item.cell_id].longitude_deg,item.demand_weight,item.dense,item.unassigned_weight,[[sid,value] for sid,value in item.allocations.items()],item.local_hour,[[candidate.satellite_id,candidate.elevation_deg] for candidate in visibility.get(item.cell_id,())],item.dense_cluster_id] for item in result.cells]
    satellite_rows=[[sid,load.assigned_weight,load.served_cell_count] for sid,load in result.satellites.items() if load.assigned_weight>0.0]
    return rows,satellite_rows,round((time.perf_counter()-started)*1000,1)

def priority_traffic_by_satellite(traffic_rows,regions,include_hotspots=False):
    """Identify priority traffic by its ground-cell origin, not satellite position."""
    if not regions and not include_hotspots:return {}
    from constellation_sim.algorithm.planning import _surface_distance_km
    loads={}
    for row in traffic_rows:
        if not (include_hotspots and bool(row[4])) and not any(_surface_distance_km(float(row[1]),float(row[2]),float(region['lat']),float(region['lon']))<=float(region['radius_km']) for region in regions):
            continue
        for satellite,amount in row[6]:
            satellite=int(satellite)
            loads[satellite]=loads.get(satellite,0.)+float(amount)
    return loads

def priority_traffic_by_region(traffic_rows,regions,positions=None,satellite_traffic=None):
    """Count traffic originating from service cells inside each region."""
    result={}
    for index,region in enumerate(regions):
        loads=priority_traffic_by_satellite(traffic_rows,[region])
        result[str(region.get("name") or f"区域{index+1}")]=loads
    return result

def install_station_forecast(stations,snapshot,duration_s):
    """Bind fetched site forecasts to the simulation timeline (t=0=start)."""
    if not snapshot or not snapshot.get("stations"):
        raise ValueError("雨强数据未覆盖仿真时段。")
    start=datetime.fromisoformat(snapshot["start_iso"])
    for station in stations:
        source=next((row for row in snapshot["stations"]
            if abs(float(row["lat"])-float(station["lat"]))<1e-3
            and abs(float(row["lon"])-float(station["lon"]))<1e-3),None)
        if source is None:
            raise ValueError(f"雨强数据没有覆盖信关站 {station.get('name','')}。")
        ends=[(datetime.fromisoformat(value)-start).total_seconds() for value in source["times"]]
        if not ends or not any(0<=value<=3600 for value in ends) or ends[-1]<float(duration_s):
            raise ValueError(f"{station.get('name','')} 的雨强数据不足以覆盖 {float(duration_s)/60:g} 分钟仿真。")
        station["forecast_rain"]={"hour_ends_s":ends,"rates_mmh":list(source["rates"]),"start_iso":snapshot["start_iso"]}

class TrafficKeyframeCache:
    """Keep compressed traffic in RAM and decode only the active keyframe."""
    def __init__(self,frames):
        self.frames=frames
        self._blob=None
        self._decoded=None

    def __getitem__(self,index):
        blob=self.frames[index]
        if blob is not self._blob:
            self._decoded=marshal.loads(zlib.decompress(blob))
            self._blob=blob
        return self._decoded

    def __len__(self):
        return len(self.frames)


def read_traffic_cache_frame(source,frame_index):
    started=time.perf_counter()
    if isinstance(source,(list,tuple,TrafficKeyframeCache)):
        blob=source[frame_index] if 0<=frame_index<len(source) else None
    else:
        row=source.execute("SELECT blob FROM frames WHERE frame_index=?",(frame_index,)).fetchone();blob=row[0] if row else None
    if blob is None:raise RuntimeError(f"业务时变缓存缺少第{frame_index}帧")
    if isinstance(blob,tuple) and len(blob)==2:traffic,satellite_traffic=blob
    else:traffic,satellite_traffic=marshal.loads(zlib.decompress(blob))
    return traffic,satellite_traffic,round((time.perf_counter()-started)*1000,1)


class SimulationWorker(QObject):
    prepared = Signal(dict)
    frame_ready = Signal(dict)
    trend_frame_ready = Signal(dict)
    progress = Signal(int, str)
    failed = Signal(str)
    finished = Signal()
    paused_changed = Signal(bool)
    display_frame_ready = Signal(dict)
    offline_planning_ready = Signal(list)

    def __init__(self, config: SimulationConfig, result_store=None):
        super().__init__(); self.config = config; self._stop = threading.Event();self.completed_naturally=False
        self._final_frame_presented=threading.Event()
        self._control_lock = threading.Lock()
        self._paused = True; self._speed = config.speed;self.result_store=result_store;self._latest_full_frame=None;self._seek_target=None
        self._display_options={"planes":config.planes,"count":config.display_plane_count,"center":config.center_plane,"page":0,"bounds":None,"station_count":len(config.stations)}
        self._planning_strategy_request=(.10,.90)
        self._planning_selection_request=None
        self._feeder_link_mode_request=None
        self._planning_reserve_request=None
        self._planning_slew_request=None
        self._antenna_switch_request=None
        self._scheduling_request=None
        self._offline_plan_requested=False;self._offline_catalog=[];self._offline_grade="轻雨";self._installed_offline_key=None
        self.audit_directory="";self._pointing_audit_previous={};self._pointing_audit_chunks=[]

    def _audit_path(self,name):
        if not self.audit_directory:
            directory=Path(self.config.scenario_directory)/"antenna_audit"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            directory.mkdir(parents=True,exist_ok=False)
            self.audit_directory=str(directory)
            (directory/"README.txt").write_text(
                "天线指向核查数据（角度为度，时间为秒）\n"
                "planned_antenna_handover.csv：每个规划时隙的天线分配与切星判定。\n"
                "planned_slot_summary.csv：每个时隙的切星数、最大夹角和未分配链路数。\n"
                "actual_antenna_pointing.csv：每个仿真帧的实际卫星几何指向；切星耗时为模型估计，并非实测天线运动。\n"
                "方位角变化按最短圆周差计算；视线夹角由两单位视线向量点积计算。\n"
                "机械轴最短转动时间采用静止起止的梯形/三角形速度曲线；两轴同时转动，取较慢轴并加捕获时间。\n"
                "切星比较使用同一时隙边界时刻的旧星与新星指向。模型尚未校核电缆缠绕、限位、风载、跟踪误差或调制解调器重锁定。\n"
                "设备示例：Calian 4m LEO 天线双轴最高 12°/s、加速度最高 6°/s²；实际应以所选设备规格为准。\n"
                "参考：https://www.calian.com/space/space-antennas/4m-broadband-leo-earth-station-antenna/\n"
                "参考：https://comtech.com/wp-content/uploads/2023/03/23_Constellation-Series_Type-0.5-XY-Ped-copy-002.pdf\n",
                encoding="utf-8")
        return Path(self.audit_directory)/name

    def _write_plan_pointing_audit(self,catalog):
        path=self._audit_path("planned_antenna_handover.csv")
        fields=("scenario","slot_start_s","gateway","antenna_id","satellite","previous_satellite",
            "previous_azimuth_deg","previous_elevation_deg","azimuth_deg","elevation_deg",
            "los_change_deg","azimuth_change_deg","elevation_change_deg","estimated_switch_s",
            "switch_window_s","switch_feasible","handover_status","prepoint_start_s","prepoint_ready_s",
            "prepoint_duration_s","handover_from_antenna_id","az_speed_deg_s","el_speed_deg_s",
            "az_accel_deg_s2","el_accel_deg_s2","acquisition_s","pointing_reference_time_s")
        with path.open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for plan in catalog:
                for slot in plan.get("slot_plans") or [plan]:
                    for link in slot.get("links",[]):
                        writer.writerow({"scenario":plan.get("rain_grade",""),"slot_start_s":slot.get("valid_from_s"),
                            "gateway":link.get("gateway"),"antenna_id":link.get("antenna_id"),
                            "satellite":link.get("satellite"),"previous_satellite":link.get("previous_satellite"),
                            "previous_azimuth_deg":link.get("previous_azimuth_deg"),
                            "previous_elevation_deg":link.get("previous_elevation_deg"),
                            "azimuth_deg":link.get("azimuth_deg"),"elevation_deg":link.get("pointing_elevation_deg"),
                            "los_change_deg":link.get("pointing_change_deg"),"azimuth_change_deg":link.get("azimuth_change_deg"),
                            "elevation_change_deg":link.get("elevation_change_deg"),
                            "estimated_switch_s":link.get("estimated_switch_s"),"switch_window_s":link.get("switch_window_s"),
                            "switch_feasible":link.get("switch_feasible"),"handover_status":link.get("handover_status"),
                            "prepoint_start_s":link.get("prepoint_start_s"),"prepoint_ready_s":link.get("prepoint_ready_s"),
                            "prepoint_duration_s":link.get("prepoint_duration_s"),
                            "handover_from_antenna_id":link.get("handover_from_antenna_id"),
                            "az_speed_deg_s":slot.get("antenna_az_slew_deg_s"),"el_speed_deg_s":slot.get("antenna_el_slew_deg_s"),
                            "az_accel_deg_s2":slot.get("antenna_az_accel_deg_s2"),"el_accel_deg_s2":slot.get("antenna_el_accel_deg_s2"),
                            "acquisition_s":slot.get("antenna_acquisition_s"),
                            "pointing_reference_time_s":link.get("pointing_reference_time_s")})
        summary_path=self._audit_path("planned_slot_summary.csv")
        with summary_path.open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("scenario","slot_start_s","link_count","handover_count","unassignable_link_count",
                "maximum_los_change_deg","switch_window_s","angle_limit_deg","steering_type",
                "az_speed_deg_s","el_speed_deg_s","az_accel_deg_s2","el_accel_deg_s2","acquisition_s",
                "priority_demand_gbps","priority_delivered_gbps","total_demand_gbps","reachable_demand_gbps"))
            for plan in catalog:
                for slot in plan.get("slot_plans") or [plan]:
                    writer.writerow((plan.get("rain_grade",""),slot.get("valid_from_s"),len(slot.get("links",[])),
                        slot.get("handover_count"),slot.get("unassignable_link_count"),
                        slot.get("maximum_pointing_change_deg"),slot.get("switch_window_s"),slot.get("pointing_limit_deg"),
                        slot.get("antenna_steering_type"),slot.get("antenna_az_slew_deg_s"),slot.get("antenna_el_slew_deg_s"),
                        slot.get("antenna_az_accel_deg_s2"),slot.get("antenna_el_accel_deg_s2"),slot.get("antenna_acquisition_s"),
                        slot.get("priority_demand_gbps"),slot.get("priority_delivered_gbps"),
                        slot.get("total_demand_gbps"),slot.get("reachable_demand_gbps")))

    def _write_frame_pointing_audit(self,frame_index,sim_time,positions,planning,planner):
        active=(planning.get("active_evaluation") or {}).get("active_links",[])
        path=self._audit_path("actual_antenna_pointing.csv")
        fields=("frame","time_s","gateway","antenna_id","satellite","azimuth_deg","elevation_deg",
            "previous_time_s","previous_satellite","previous_azimuth_deg","previous_elevation_deg",
            "azimuth_change_deg","elevation_change_deg","los_change_deg","elapsed_s","event",
            "minimum_switch_s","switch_window_s","switch_feasible","tracking_az_rate_deg_s",
            "tracking_el_rate_deg_s","tracking_axis_feasible","planned_switch_s","planned_status","rate_gbps")
        # Orbit rows are emitted in satellite-id order. Avoid indexing all
        # 20,000 positions for an audit that reads at most 80 active links.
        by_id=None
        rows=[] if active else [{"frame":frame_index,"time_s":sim_time,"event":"no_active_links"}]
        for link in active:
            gateway=int(link["gateway"]);antenna=link.get("antenna_id")
            satellite=int(link["satellite"])
            if 0<=satellite<len(positions) and int(positions[satellite][0])==satellite:
                position=positions[satellite]
            else:
                if by_id is None:by_id={int(row[0]):row for row in positions}
                position=by_id.get(satellite)
            if antenna is None or position is None:continue
            antenna=int(antenna);pointing=_station_pointing(self.config.stations[gateway],position)
            previous=self._pointing_audit_previous.get((gateway,antenna))
            if previous is not None and sim_time<=previous["time_s"]:previous=None
            delta_az=delta_el=los_angle=elapsed=needed=None;event="initial"
            if previous is not None:
                delta_az=abs((pointing["azimuth_deg"]-previous["azimuth_deg"]+180.)%360.-180.)
                delta_el=abs(pointing["pointing_elevation_deg"]-previous["elevation_deg"])
                cosine=max(-1.,min(1.,sum(a*b for a,b in zip(pointing["los_unit"],previous["los_unit"]))))
                los_angle=math.degrees(math.acos(cosine));elapsed=sim_time-previous["time_s"]
                event="handover" if satellite!=previous["satellite"] else "reentry" if elapsed>self.config.step_s*1.5 else "tracking"
                if event=="handover":
                    model=planner.config
                    needed=(model.electronic_switch_ms/1000. if model.antenna_steering_type=="electronic" else
                        max(_axis_slew_seconds(delta_az,model.antenna_az_slew_deg_s,model.antenna_az_accel_deg_s2),
                            _axis_slew_seconds(delta_el,model.antenna_el_slew_deg_s,model.antenna_el_accel_deg_s2))+model.antenna_acquisition_s)
            prepoint_start=link.get("prepoint_start_s")
            prepoint_ready=link.get("prepoint_ready_s")
            standby_transfer=(event=="handover" and link.get("handover_from_antenna_id") is not None
                              and prepoint_start is not None and prepoint_ready is not None)
            available_switch_s=(max(0.,float(prepoint_ready)-max(float(prepoint_start),float(previous["time_s"])))
                                if standby_transfer else float(link.get("switch_window_s",planner.config.antenna_switch_window_s)))
            if standby_transfer:event="standby_prepoint_handover"
            rows.append({"frame":frame_index,"time_s":sim_time,"gateway":gateway,"antenna_id":antenna,
                "satellite":satellite,"azimuth_deg":pointing["azimuth_deg"],"elevation_deg":pointing["pointing_elevation_deg"],
                "previous_time_s":previous["time_s"] if previous else "","previous_satellite":previous["satellite"] if previous else "",
                "previous_azimuth_deg":previous["azimuth_deg"] if previous else "","previous_elevation_deg":previous["elevation_deg"] if previous else "",
                "azimuth_change_deg":round(delta_az,3) if delta_az is not None else "",
                "elevation_change_deg":round(delta_el,3) if delta_el is not None else "",
                "los_change_deg":round(los_angle,3) if los_angle is not None else "",
                "elapsed_s":elapsed if elapsed is not None else "","event":event,
                "minimum_switch_s":round(needed,3) if needed is not None else "",
                "switch_window_s":round(available_switch_s,3),
                "switch_feasible":needed<=available_switch_s+1e-9 if needed is not None else "",
                "tracking_az_rate_deg_s":round(delta_az/elapsed,3) if event=="tracking" and elapsed else "",
                "tracking_el_rate_deg_s":round(delta_el/elapsed,3) if event=="tracking" and elapsed else "",
                "tracking_axis_feasible":(delta_az/elapsed<=planner.config.antenna_az_slew_deg_s+1e-9 and
                    delta_el/elapsed<=planner.config.antenna_el_slew_deg_s+1e-9) if event=="tracking" and elapsed and
                    planner.config.antenna_steering_type=="mechanical" else "",
                "planned_switch_s":link.get("estimated_switch_s",""),"planned_status":link.get("handover_status",""),
                "rate_gbps":link.get("rate_gbps",0)})
            self._pointing_audit_previous[(gateway,antenna)]={"time_s":sim_time,"satellite":satellite,
                "azimuth_deg":pointing["azimuth_deg"],"elevation_deg":pointing["pointing_elevation_deg"],
                "los_unit":pointing["los_unit"]}
        if rows:
            # Buffer per-frame audit rows. Synchronous disk writes can stall a
            # one-second simulation frame; flush once after the run finishes.
            stream=io.StringIO(newline="")
            writer=csv.DictWriter(stream,fieldnames=fields)
            if not self._pointing_audit_chunks:writer.writeheader()
            writer.writerows(rows)
            self._pointing_audit_chunks.append(stream.getvalue())

    def _flush_frame_pointing_audit(self):
        if not self._pointing_audit_chunks:return
        path=self._audit_path("actual_antenna_pointing.csv")
        with path.open("w",encoding="utf-8",newline="") as stream:
            stream.writelines(self._pointing_audit_chunks)
        self._pointing_audit_chunks.clear()

    def set_display_options(self,options):
        with self._control_lock:self._display_options=dict(options)

    @Slot(float,float)
    def set_planning_weights(self,capacity_weight,delay_weight):
        total=max(0.,float(capacity_weight))+max(0.,float(delay_weight))
        if total<=0:return
        with self._control_lock:
            self._planning_strategy_request=(max(0.,float(capacity_weight))/total,max(0.,float(delay_weight))/total)

    def latest_full_frame(self):
        with self._control_lock:return self._latest_full_frame

    @Slot()
    def request_offline_planning(self,capacity_weight=None,delay_weight=None,capacity_reserve_ratio=None,selection_strategy=None,max_pointing_change_deg=None,antenna_switch=None,feeder_link_mode=None):
        with self._control_lock:
            self._offline_plan_requested=True
            if capacity_weight is not None and delay_weight is not None:self._planning_strategy_request=(float(capacity_weight),float(delay_weight))
            if capacity_reserve_ratio is not None:self._planning_reserve_request=max(0.,float(capacity_reserve_ratio))
            if selection_strategy is not None:self._planning_selection_request=str(selection_strategy)
            if feeder_link_mode is not None:self._feeder_link_mode_request=str(feeder_link_mode)
            if max_pointing_change_deg is not None:self._planning_slew_request=max(0.,float(max_pointing_change_deg))
            if antenna_switch is not None:self._antenna_switch_request=tuple(antenna_switch)

    def set_scheduling_parameters(self,evaluation_s,adjust_s,route_s,hold_s,capacity_threshold,switching_loss):
        with self._control_lock:self._scheduling_request=(float(evaluation_s),float(adjust_s),float(route_s),float(hold_s),float(capacity_threshold),float(switching_loss))

    @Slot(str)
    def set_offline_rain_grade(self,grade):
        with self._control_lock:self._offline_grade=str(grade);self._installed_offline_key=None

    @Slot()
    def run(self):
        try:
            cfg = self.config
            simulation_epoch=datetime.fromisoformat(cfg.simulation_start_utc).astimezone(timezone.utc)
            analytic_walker = cfg.source == "walker" and cfg.eccentricity <= 0.000001
            analytic_params = [];tle_records=[]
            self.progress.emit(2, "准备阶段 1/4：检查场景参数")
            if cfg.source == "walker":
                if cfg.walker_mode not in ("multi_shell","document_4_shell") and cfg.satellite_count%cfg.planes:
                    raise ValueError("单壳层Walker卫星总数必须能被轨道面数量整除")
                shells=cfg.walker_shells if cfg.walker_mode in ("multi_shell","document_4_shell") and cfg.walker_shells else [{"name":"L1","altitude_km":cfg.altitude_km,"inclination_deg":cfg.inclination_deg,"planes":cfg.planes,"per_plane":cfg.satellite_count//cfg.planes}]
                cfg.satellite_count=sum(int(x["planes"])*int(x["per_plane"]) for x in shells);cfg.planes=sum(int(x["planes"]) for x in shells)
                constellation_spec={"cache_version":2,"shells":shells,"layout":cfg.walker_layout,
                                    "eccentricity":cfg.eccentricity,"arg_perigee_deg":cfg.arg_perigee_deg,
                                    "epoch_utc":simulation_epoch.isoformat()}
                constellation_key=hashlib.sha256(json.dumps(constellation_spec,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()[:24]
                constellation_root=ROOT/"simulation_cache"/"constellation";constellation_root.mkdir(parents=True,exist_ok=True)
                constellation_path=constellation_root/f"{constellation_key}.tles"
                cached_tle_records=[];cached_satellites=[];cached_epoch=None;constellation_cache_reused=False
                if constellation_path.is_file():
                    try:
                        cached_tle_records=read_tle_records(constellation_path)[0]
                        if len(cached_tle_records)==cfg.satellite_count:
                            if not analytic_walker:cached_satellites,cached_epoch,_,_=read_tle_file(constellation_path)
                            constellation_cache_reused=analytic_walker or len(cached_satellites)==cfg.satellite_count
                    except (OSError,ValueError,TypeError):pass
                if not constellation_cache_reused:cached_tle_records=[];cached_satellites=[]
                per_plane=int(shells[0]["per_plane"]);satellites=[];satellite_planes=[];satellite_slots=[];satellite_shells=[];satellite_labels=[];shell_runs=[]
                method="向量化圆轨道参数" if analytic_walker else "Walker TLE"
                self.progress.emit(10, f"准备阶段 2/4：正在生成 {cfg.satellite_count:,} 颗卫星的{method}")
                with tempfile.TemporaryDirectory(prefix="hypatia_qt_") as tmp:
                    sat_offset=plane_offset=0;epoch=None;perigees=[];apogees=[]
                    for shell_index,shell in enumerate(shells):
                        shell_planes=int(shell["planes"]);shell_per_plane=int(shell["per_plane"]);altitude=float(shell["altitude_km"]);inclination=float(shell["inclination_deg"])
                        semi_major_m=EARTH_RADIUS_M+altitude*1000;perigee=(semi_major_m*(1-cfg.eccentricity)-EARTH_RADIUS_M)/1000;apogee=(semi_major_m*(1+cfg.eccentricity)-EARTH_RADIUS_M)/1000
                        if perigee<100:raise ValueError(f"壳层 {shell.get('name',shell_index+1)} 的近地点高度仅 {perigee:.1f} km，低于100 km")
                        angular_rate=math.sqrt(MU/(semi_major_m**3));mean_motion=angular_rate*86400/(2*math.pi)
                        if analytic_walker:
                            shell_sats=[None]*(shell_planes*shell_per_plane);shell_epoch=simulation_epoch
                            raan_span=math.pi if cfg.walker_layout=="star" else 2*math.pi
                            for local_plane in range(shell_planes):
                                raan=raan_span*local_plane/shell_planes
                                for slot in range(shell_per_plane):
                                    phase=2*math.pi*(slot/shell_per_plane+local_plane/(shell_planes*shell_per_plane))
                                    analytic_params.append((semi_major_m,math.radians(inclination),raan,phase,angular_rate))
                                    label=f"{shell.get('name',f'L{shell_index+1}')}-P{local_plane+1:03d}-S{slot+1:03d}"
                                    if not constellation_cache_reused:tle_records.append(_analytic_tle_record(label,sat_offset+local_plane*shell_per_plane+slot+1,inclination,math.degrees(raan),math.degrees(phase),mean_motion,simulation_epoch))
                        elif constellation_cache_reused:
                            shell_sats=cached_satellites[sat_offset:sat_offset+shell_planes*shell_per_plane];shell_epoch=cached_epoch
                        else:
                            tle_path=Path(tmp)/f"walker_shell_{shell_index+1}.tles"
                            satgen.generate_tles_from_scratch_manual(str(tle_path),f"QT-{shell.get('name',shell_index+1)}",shell_planes,shell_per_plane,False,inclination,cfg.eccentricity,cfg.arg_perigee_deg,mean_motion,180.0 if cfg.walker_layout=="star" else 360.0)
                            shell_records=[_tle_with_epoch(_tle_with_number(record,sat_offset+index+1),simulation_epoch)
                                           for index,record in enumerate(read_tle_records(tle_path)[0])]
                            tle_path.write_text(f"{shell_planes} {shell_per_plane}\n"+"\n".join(line for record in shell_records for line in record)+"\n",encoding="utf-8")
                            shell_sats,shell_epoch,_,_=read_tle_file(tle_path)
                            tle_records.extend(shell_records)
                        epoch=epoch or shell_epoch;satellites.extend(shell_sats)
                        for local_plane in range(shell_planes):
                            satellite_planes.extend([plane_offset+local_plane]*shell_per_plane);satellite_slots.extend(range(shell_per_plane));satellite_labels.extend(f"{shell.get('name',f'L{shell_index+1}')}-P{local_plane+1:03d}-S{slot+1:03d}" for slot in range(shell_per_plane))
                            satellite_shells.extend([shell_index]*shell_per_plane)
                        shell_runs.append({**shell,"satellite_offset":sat_offset,"plane_offset":plane_offset});sat_offset+=len(shell_sats);plane_offset+=shell_planes;perigees.append(perigee);apogees.append(apogee)
                    perigee_altitude_km=min(perigees);apogee_altitude_km=max(apogees)
                if constellation_cache_reused:tle_records=cached_tle_records
            else:
                self.progress.emit(10, "准备阶段 2/4：正在读取并解析TLE文件")
                satellites, _source_tle_epoch, file_planes, file_per_plane = read_tle_file(Path(cfg.tle_path))
                epoch=simulation_epoch
                if cfg.satellite_count > 0:
                    satellites = satellites[:cfg.satellite_count]
                tle_records=read_tle_records(Path(cfg.tle_path))[0][:len(satellites)]
                if cfg.max_isl > 0 and not file_planes:
                    raise ValueError("启用星间链路的TLE文件须在首行提供‘轨道面数 每面卫星数’，并按轨道面顺序排列卫星；无法从任意TLE行序可靠推断轨道邻接")
                if file_planes and len(satellites) != file_planes * file_per_plane:
                    raise ValueError("TLE卫星截取数量破坏了轨道面结构，请导入完整文件或调整卫星数量")
                if file_planes and len(satellites) == file_planes * file_per_plane:
                    cfg.planes = file_planes
                if len(satellites) % cfg.planes:
                    raise ValueError("导入的卫星数量必须能被轨道面数量整除")
                per_plane = len(satellites) // cfg.planes
                satellite_planes=[sid//per_plane for sid in range(len(satellites))];satellite_slots=[sid%per_plane for sid in range(len(satellites))]
                satellite_shells=[0]*len(satellites)
                satellite_labels=[f"P{satellite_planes[sid]+1:03d}-S{satellite_slots[sid]+1:03d}" for sid in range(len(satellites))]
                shell_runs=[{"name":"TLE","planes":cfg.planes,"per_plane":per_plane,"satellite_offset":0,"plane_offset":0}]
            if len(tle_records)!=len(satellites):raise ValueError("卫星 TLE 数量与轨道对象数量不一致")
            tle_asset=Path(cfg.scenario_directory)/"base_data"/"satellites.tles"
            tle_asset.parent.mkdir(parents=True,exist_ok=True)
            if cfg.source=="walker" and constellation_cache_reused:
                if tle_asset!=constellation_path:shutil.copy2(constellation_path,tle_asset)
            else:
                temporary_tle=tle_asset.with_suffix(".building.tles")
                tle_header=[f"{cfg.planes} {len(satellites)//cfg.planes}"] if len(satellites)%cfg.planes==0 and all(int(shell["per_plane"])==len(satellites)//cfg.planes for shell in shell_runs) else []
                temporary_tle.write_text("\n".join((*tle_header,*(line for record in tle_records for line in record)))+"\n",encoding="utf-8")
                temporary_tle.replace(tle_asset)
            if cfg.source=="walker" and not constellation_cache_reused:shutil.copy2(tle_asset,constellation_path)
            tle_asset_hash=hashlib.sha256(tle_asset.read_bytes()).hexdigest()
            shared_tle_root=ROOT/"simulation_cache"/"tle";shared_tle_root.mkdir(parents=True,exist_ok=True)
            shared_tle_asset=shared_tle_root/f"{tle_asset_hash[:24]}.tles"
            if not shared_tle_asset.is_file():shutil.copy2(tle_asset,shared_tle_asset)
            self.progress.emit(45, f"准备阶段 2/4完成：已建立 {len(satellites):,} 个轨道传播对象")
            traffic_cells = []
            traffic_model = None
            if cfg.traffic_enabled:
                if cfg.traffic_grid_path:
                    traffic_cells = load_cells_csv(cfg.traffic_grid_path)
                else:
                    # Built-in global demonstration grid. Import a WorldPop/H3
                    # CSV when real population weights are required.
                    traffic_cells = []
                    for lat_index, lat in enumerate(range(-85, 86, 5)):
                        area_weight = max(0.04, math.cos(math.radians(lat)) ** 2)
                        for lon_index, lon in enumerate(range(-175, 180, 5)):
                            if not is_demo_land(float(lat), float(lon)):
                                continue
                            variation = 0.72 + 0.28 * (
                                0.5 + 0.5 * math.sin(math.radians(lon * 3 + lat * 2)))
                            weight = area_weight * variation
                            cell_id = f"G{lat_index:02d}-{lon_index:02d}"
                            traffic_cells.append(TrafficCell(
                                cell_id, float(lat), float(lon), weight, weight))
                # The percentage is the surrounding region's share of all
                # traffic, rather than a multiplier of its large population.
                neighbour_share=max(0.,min(.95,cfg.traffic_outside_china_percent/100.))
                china_total=sum(cell.base_weight for cell in traffic_cells if is_china_traffic_cell(cell.latitude_deg,cell.longitude_deg))
                neighbour_total=sum(cell.base_weight for cell in traffic_cells if not is_china_traffic_cell(cell.latitude_deg,cell.longitude_deg)
                                    and 5.<=cell.latitude_deg<=55. and 65.<=cell.longitude_deg<=145.)
                outside_scale=(china_total*neighbour_share/max(1e-9,1.-neighbour_share)/neighbour_total) if neighbour_total>0 else 0.
                scoped_cells = []
                for cell in traffic_cells:
                    in_china=is_china_traffic_cell(cell.latitude_deg,cell.longitude_deg)
                    if not in_china and not (5.<=cell.latitude_deg<=55. and 65.<=cell.longitude_deg<=145.):continue
                    scale = 1.0 if in_china else outside_scale
                    if scale > 0.0:
                        scoped_cells.append(TrafficCell(
                            cell.cell_id, cell.latitude_deg, cell.longitude_deg,
                            cell.base_weight * scale, cell.population * scale,
                            cell.enabled))
                traffic_cells = scoped_cells
                traffic_model = TrafficModel(traffic_cells, TrafficModelConfig(
                    dense_percentile=cfg.traffic_dense_percentile,
                    dense_max_satellites=cfg.traffic_dense_max_satellites,
                    dense_cluster_radius_km=cfg.traffic_cluster_radius_km,
                    min_elevation_deg=cfg.min_elevation_deg,
                    random_sigma=cfg.traffic_random_sigma,
                    total_reference_gbps=cfg.traffic_total_gbps,
                ))
            if cfg.isl_pattern == "3isl_brick" and any(int(x["planes"])%2 or int(x["per_plane"])%2 for x in shell_runs):
                raise ValueError("3-ISL固定砖墙构型要求每个壳层的轨道面数和每轨卫星数均为偶数")
            if cfg.seam_enabled and not 0 <= cfg.seam_after_plane < cfg.planes:
                raise ValueError(f"缝隙起始轨道面必须在1到{cfg.planes}之间")
            self.progress.emit(55, f"准备阶段 3/4：正在生成{('3-ISL固定砖墙' if cfg.isl_pattern == '3isl_brick' else '4-ISL规则网格')}候选")
            import numpy as np
            cache_root=ROOT/"simulation_cache";cache_root.mkdir(parents=True,exist_ok=True)
            topology_spec={"cache_version":1,"shells":[[int(shell["planes"]),int(shell["per_plane"]),int(shell["satellite_offset"])] for shell in shell_runs],
                           "isl_pattern":cfg.isl_pattern,"seam_enabled":cfg.seam_enabled}
            topology_key=hashlib.sha256(json.dumps(topology_spec,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()[:24]
            topology_root=cache_root/"topology";topology_root.mkdir(parents=True,exist_ok=True)
            topology_path=topology_root/f"{topology_key}.npz";topology_cache_reused=False
            if topology_path.is_file():
                try:
                    with np.load(topology_path) as stored_topology:
                        candidates=stored_topology["candidates"].tolist();seam_candidates=stored_topology["seams"].tolist()
                    topology_cache_reused=True
                except (OSError,ValueError,KeyError):topology_cache_reused=False
            if not topology_cache_reused:
                candidates=[];seam_candidates=[]
                for shell in shell_runs:
                    local,local_seams=make_candidates(int(shell["planes"]),int(shell["per_plane"]),cfg.isl_pattern,cfg.seam_enabled,int(shell["planes"])-1)
                    offset=int(shell["satellite_offset"]);candidates.extend((a+offset,b+offset,k) for a,b,k in local);seam_candidates.extend((a+offset,b+offset,k) for a,b,k in local_seams)
                temporary_topology=topology_path.with_suffix(".building.npz")
                np.savez_compressed(temporary_topology,candidates=np.asarray(candidates,dtype=np.int64).reshape(-1,3),seams=np.asarray(seam_candidates,dtype=np.int64).reshape(-1,3))
                temporary_topology.replace(topology_path)
            if any(satellite_shells[a]!=satellite_shells[b] for a,b,_kind in candidates+seam_candidates):
                raise RuntimeError("ISL候选生成错误：检测到跨壳层链路")
            expected_same=sum(int(shell["planes"])*int(shell["per_plane"]) for shell in shell_runs)
            actual_same=sum(kind==0 for _a,_b,kind in candidates)
            if actual_same!=expected_same:
                raise RuntimeError(f"同轨ISL候选不完整：应为 {expected_same} 条，实际 {actual_same} 条")
            diagnostic_path=str(Path(cfg.result_directory)/"time_variation.jsonl") if cfg.result_directory else ""
            append_diagnostic(diagnostic_path,"isl_candidates",shell_count=len(shell_runs),same_candidates=actual_same,cross_candidates=sum(kind==1 for _a,_b,kind in candidates),seam_candidates=len(seam_candidates),cross_shell_candidates=0)
            candidate_array=np.asarray(candidates,dtype=np.int64) if candidates else np.empty((0,3),dtype=np.int64)
            modcod_table = load_modcod_table(cfg.modcod_table_path) if cfg.modcod_table_path else (S2_AND_S2X_MODCOD_TABLE if cfg.planning_selection_strategy=="slot_tracking" else DEFAULT_MODCOD_TABLE)
            planner = SlowFastLoopPlanner(cfg.stations, PlannerConfig(
                planning_period_s=cfg.planning_period_s,
                planning_horizon_s=cfg.planning_horizon_s,
                planning_slot_s=cfg.planning_slot_s,
                fast_evaluation_period_s=cfg.fast_evaluation_period_s,
                fast_adjust_period_s=cfg.fast_adjust_period_s,
                route_update_period_s=cfg.route_update_period_s,
                freeze_window_s=cfg.planning_freeze_window_s,
                bandwidth_mhz=cfg.feeder_bandwidth_mhz,
                snr_margin_db=cfg.snr_margin_db,
                feeder_frequency_ghz=cfg.feeder_frequency_ghz,
                feeder_rolloff=cfg.feeder_rolloff,
                satellite_eirp_dbw=cfg.satellite_eirp_dbw,
                gateway_gt_dbk=cfg.gateway_gt_dbk,
                gateway_array_loss_db=cfg.gateway_array_loss_db,
                reference_satellite_altitude_km=cfg.altitude_km,
                capacity_threshold_ratio=cfg.capacity_threshold_percent / 100.0,
                switching_loss_ratio=cfg.switching_loss_percent / 100.0,
                modcod_table=modcod_table,
                rain_enabled=cfg.rain_enabled,
                rain_sense_sigma=cfg.rain_sense_sigma,
                rain_forecast_hours=cfg.rain_forecast_hours,
                rain_use_p90=cfg.rain_use_p90,
                traffic_landing_ratio=cfg.traffic_landing_percent / 100.0,
                geo_interference_enabled=cfg.geo_interference_enabled,
                geo_satellite_count=cfg.geo_satellite_count,
                gso_i_over_n_db=cfg.gso_i_over_n_db,
                gso_protection_angle_deg=cfg.gso_protection_angle_deg,
                capacity_weight=cfg.planning_capacity_weight,
                delay_weight=cfg.planning_delay_weight,
                selection_strategy=cfg.planning_selection_strategy,
                feeder_link_mode=cfg.feeder_link_mode,
                rain_field="forecast" if cfg.rain_source in ("imerg_csv","weather_forecast") else "synthetic_field",
                capacity_reserve_ratio=cfg.planning_capacity_reserve_percent / 100.0,
                priority_task_regions=tuple(cfg.priority_task_regions),
                shell_ranges=tuple({"name":str(shell.get("name",f"L{index+1}")),
                    "start":int(shell["satellite_offset"]),
                    "end":int(shell["satellite_offset"])+int(shell["planes"])*int(shell["per_plane"])}
                    for index,shell in enumerate(shell_runs)),
                planning_exit_limit_per_source=8,
                realtime_exit_limit_per_source=8,
            )) if cfg.planning_enabled else None
            self.progress.emit(80, f"准备阶段 3/4完成：有效候选 {len(candidates):,} 条，缝隙禁用候选 {len(seam_candidates):,} 条")
            if not 0 <= cfg.center_plane < cfg.planes:
                raise ValueError(f"中心轨道面必须在 1 到 {cfg.planes} 之间")
            total_frames = max(1, int(math.floor(cfg.duration_s / cfg.step_s)) + 1)
            orbit_cache=None;orbit_cache_path="";orbit_cache_reused=False;cache_key="";orbit_cache_bytes=total_frames*len(satellites)*6*4
            cache_limit_bytes=1024*1024*1024
            # Keep an on-disk orbit cache even when it is too large to load
            # into RAM.  A memory map avoids recomputing the orbit and also
            # lets dependent traffic and gateway stages reuse their own cache.
            if total_frames and satellites:
                import numpy as np
                # Content-addressed stage assets live outside the full-scenario
                # directory, so unrelated parameter edits can reuse them.
                tle_signature=""
                if cfg.source=="tle" and Path(cfg.tle_path).is_file():
                    tle_signature=file_content_hash(cfg.tle_path)
                cache_spec={"cache_version":3,"source":cfg.source,"tle":tle_signature,"shells":cfg.walker_shells,"count":len(satellites),"planes":cfg.planes,"layout":cfg.walker_layout,"altitude":cfg.altitude_km,"inclination":cfg.inclination_deg,"eccentricity":cfg.eccentricity,"arg_perigee":cfg.arg_perigee_deg,"duration":cfg.duration_s,"step":cfg.step_s,"epoch_utc":simulation_epoch.isoformat()}
                cache_key=hashlib.sha256(json.dumps(cache_spec,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
                orbit_root=cache_root/"orbit";orbit_root.mkdir(parents=True,exist_ok=True)
                cache_file=orbit_root/f"{cache_key}.npy";meta_file=orbit_root/f"{cache_key}.json"
                if cache_file.is_file() and meta_file.is_file():
                    try:
                        meta=json.loads(meta_file.read_text(encoding="utf-8"))
                        if (meta.get("shape")==[total_frames,len(satellites),6]
                                and meta.get("dtype")=="float32"
                                and meta.get("spec")==cache_spec):
                            orbit_cache=np.load(cache_file,mmap_mode="r" if orbit_cache_bytes>cache_limit_bytes else None)
                            orbit_cache_path=str(cache_file);orbit_cache_reused=True
                    except Exception:orbit_cache=None
                if orbit_cache is None:
                    self.progress.emit(82,f"准备阶段 4/4：预计算 {total_frames:,} 帧轨道位置（约 {orbit_cache_bytes/1024/1024:.0f} MB）")
                    temporary=cache_file.with_suffix(".building.npy");orbit_cache=np.lib.format.open_memmap(temporary,mode="w+",dtype="float32",shape=(total_frames,len(satellites),6))
                    cache_observer=ephem.Observer();cache_observer.lat="0";cache_observer.lon="0";cache_observer.elevation=0
                    for cache_index in range(total_frames):
                        if self._stop.is_set():return
                        cache_time=min(cache_index*cfg.step_s,cfg.duration_s)
                        if analytic_walker:
                            params=np.asarray(analytic_params,dtype=float);radius=params[:,0];inc=params[:,1];raan=params[:,2];u=params[:,3]+params[:,4]*cache_time
                            cos_u=np.cos(u);sin_u=np.sin(u);cos_o=np.cos(raan);sin_o=np.sin(raan);cos_i=np.cos(inc);sin_i=np.sin(inc)
                            x=radius*(cos_o*cos_u-sin_o*sin_u*cos_i);y=radius*(sin_o*cos_u+cos_o*sin_u*cos_i);z=radius*sin_u*sin_i
                            earth_angle=greenwich_sidereal_angle(epoch)+7.2921150e-5*cache_time;ce=math.cos(earth_angle);se=math.sin(earth_angle);xe=ce*x+se*y;ye=-se*x+ce*y
                            orbit_cache[cache_index,:,0]=np.degrees(np.arctan2(z,np.sqrt(xe*xe+ye*ye)));orbit_cache[cache_index,:,1]=np.degrees(np.arctan2(ye,xe));orbit_cache[cache_index,:,2]=radius-EARTH_RADIUS_M;orbit_cache[cache_index,:,3]=xe;orbit_cache[cache_index,:,4]=ye;orbit_cache[cache_index,:,5]=z
                        else:
                            cache_observer.date=epoch+timedelta(seconds=cache_time)
                            for sid,satellite in enumerate(satellites):
                                satellite.compute(cache_observer);lat=math.degrees(float(satellite.sublat));lon=math.degrees(float(satellite.sublong));alt=float(satellite.elevation);x,y,z=geodetic_to_ecef(lat,lon,alt);orbit_cache[cache_index,sid]=lat,lon,alt,x,y,z
                        if cache_index%max(1,total_frames//50)==0:self.progress.emit(82+round(15*(cache_index+1)/total_frames),f"准备阶段 4/4：轨道缓存 {cache_index+1:,}/{total_frames:,} 帧")
                    orbit_cache.flush();del orbit_cache
                    if cache_file.exists():cache_file.unlink()
                    temporary.replace(cache_file);meta_file.write_text(json.dumps({"shape":[total_frames,len(satellites),6],"dtype":"float32","spec":cache_spec},ensure_ascii=False),encoding="utf-8");orbit_cache=np.load(cache_file,mmap_mode="r" if orbit_cache_bytes>cache_limit_bytes else None);orbit_cache_path=str(cache_file)
            isl_model_spec={"cache_version":1,"topology_key":topology_key,"orbit_key":cache_key,
                            "max_isl_km":cfg.max_isl_km,"latitude_limit_deg":cfg.latitude_limit_deg,
                            "seam_after_plane":cfg.seam_after_plane,"walker_layout":cfg.walker_layout}
            isl_model_key=hashlib.sha256(json.dumps(isl_model_spec,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()[:24]
            isl_model_root=cache_root/"isl_model";isl_model_root.mkdir(parents=True,exist_ok=True)
            isl_model_file=isl_model_root/f"{isl_model_key}.json";isl_model_reused=False
            if isl_model_file.is_file():
                try:isl_model_reused=json.loads(isl_model_file.read_text(encoding="utf-8")).get("spec")==isl_model_spec
                except (OSError,ValueError,TypeError):pass
            if not isl_model_reused:
                temporary_isl=isl_model_file.with_suffix(".building.json")
                temporary_isl.write_text(json.dumps({"spec":isl_model_spec},ensure_ascii=False,separators=(",",":")),encoding="utf-8")
                temporary_isl.replace(isl_model_file)
            traffic_cache_connection=None;traffic_cache_blobs=None;traffic_cache_path="";traffic_cache_reused=False;traffic_key="";traffic_source_signature="";compressed_bytes=0;traffic_update_period_s=30.0;traffic_keyframe_count=0
            if traffic_model is not None and orbit_cache is not None:
                traffic_update_period_s=30.0
                traffic_stride=max(1,int(math.ceil(traffic_update_period_s/cfg.step_s)))
                traffic_keyframes=list(range(0,total_frames,traffic_stride))
                if traffic_keyframes[-1]!=total_frames-1:traffic_keyframes.append(total_frames-1)
                traffic_keyframe_count=len(traffic_keyframes)
                traffic_source_signature=""
                if cfg.traffic_grid_path and Path(cfg.traffic_grid_path).is_file():
                    traffic_source_signature=file_content_hash(cfg.traffic_grid_path)
                traffic_spec={"cache_version":4,"access_split_policy":"normal2_dense4","orbit_key":cache_key,"grid":traffic_source_signature,"cells":len(traffic_cells),"outside_china_percent":cfg.traffic_outside_china_percent,"min_elevation":cfg.min_elevation_deg,"dense_percentile":cfg.traffic_dense_percentile,"dense_max_satellites":cfg.traffic_dense_max_satellites,"random_sigma":cfg.traffic_random_sigma,"total_gbps":cfg.traffic_total_gbps,"cluster_radius":cfg.traffic_cluster_radius_km,"frames":total_frames,"step":cfg.step_s,"update_period_s":traffic_update_period_s,"keyframes":traffic_keyframes}
                traffic_key=hashlib.sha256(json.dumps(traffic_spec,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
                traffic_root=cache_root/"traffic";traffic_root.mkdir(parents=True,exist_ok=True)
                traffic_file=traffic_root/f"{traffic_key}.sqlite";traffic_cache_path=str(traffic_file)
                traffic_cache_connection=sqlite3.connect(str(traffic_file),check_same_thread=False);traffic_cache_connection.execute("PRAGMA journal_mode=WAL");traffic_cache_connection.execute("PRAGMA synchronous=NORMAL");traffic_cache_connection.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)");traffic_cache_connection.execute("CREATE TABLE IF NOT EXISTS frames(frame_index INTEGER PRIMARY KEY,blob BLOB NOT NULL)")
                encoded_spec=json.dumps(traffic_spec,sort_keys=True,ensure_ascii=False,separators=(",",":"))
                stored=traffic_cache_connection.execute("SELECT value FROM metadata WHERE key='spec'").fetchone();count=traffic_cache_connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
                traffic_cache_reused=bool(stored and stored[0]==encoded_spec and count==traffic_keyframe_count)
                if not traffic_cache_reused:
                    if stored and stored[0]!=encoded_spec:
                        traffic_cache_connection.execute("DELETE FROM frames");count=0
                    traffic_cache_connection.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES('spec',?)",(encoded_spec,));traffic_cache_connection.commit()
                    existing={row[0] for row in traffic_cache_connection.execute("SELECT frame_index FROM frames")};missing=[index for index in traffic_keyframes if index not in existing]
                    completed=traffic_keyframe_count-len(missing)
                    # Business preparation runs sequentially in this worker.
                    # The cache remains sparse (one keyframe every 30 seconds),
                    # avoiding process startup, IPC copies and scheduling stalls.
                    self.progress.emit(82+round(15*completed/traffic_keyframe_count),f"准备阶段 4/4：顺序计算业务关键帧 {completed:,}/{traffic_keyframe_count:,}…")
                    for cache_index in missing:
                        if self._stop.is_set():return
                        cached=np.asarray(orbit_cache[cache_index]);position_array=np.empty((len(satellites),5),dtype=np.float64);position_array[:,0]=np.arange(len(satellites));position_array[:,1]=satellite_planes;position_array[:,2:5]=cached[:,0:3]
                        traffic_rows,satellite_rows,_=compute_traffic_rows(traffic_model,traffic_cells,position_array,cfg.min_elevation_deg,epoch+timedelta(seconds=min(cache_index*cfg.step_s,cfg.duration_s)))
                        blob=zlib.compress(marshal.dumps((traffic_rows,satellite_rows)),1);traffic_cache_connection.execute("INSERT OR REPLACE INTO frames(frame_index,blob) VALUES(?,?)",(cache_index,blob));completed+=1
                        if completed%5==0:traffic_cache_connection.commit()
                        if completed%max(1,traffic_keyframe_count//50)==0:self.progress.emit(82+round(15*completed/traffic_keyframe_count),f"准备阶段 4/4：业务关键帧 {completed:,}/{traffic_keyframe_count:,}（顺序计算）")
                    traffic_cache_connection.commit()
                # Keep the immutable keyframes compressed in RAM. Decoding every
                # keyframe here can expand a small SQLite cache into many GB.
                compressed_bytes=traffic_cache_connection.execute("SELECT COALESCE(SUM(LENGTH(blob)),0) FROM frames").fetchone()[0]
                if compressed_bytes<=512*1024*1024:
                    self.progress.emit(97,f"准备阶段 4/4：正在解码 {traffic_keyframe_count} 个业务关键帧（{compressed_bytes/1024/1024:.1f} MB）")
                    compressed_keyframes={}
                    for cache_index,blob in traffic_cache_connection.execute("SELECT frame_index,blob FROM frames ORDER BY frame_index"):
                        if cache_index in traffic_keyframes:compressed_keyframes[cache_index]=blob
                    if len(compressed_keyframes)==traffic_keyframe_count:
                        traffic_frames=[None]*total_frames;active_key=traffic_keyframes[0];next_key_index=1
                        for frame_index in range(total_frames):
                            if next_key_index<len(traffic_keyframes) and frame_index>=traffic_keyframes[next_key_index]:active_key=traffic_keyframes[next_key_index];next_key_index+=1
                            traffic_frames[frame_index]=compressed_keyframes[active_key]
                        traffic_cache_blobs=TrafficKeyframeCache(traffic_frames)
            gateway_deployment={"status":"使用手动设置资源","algorithm":"手动设置","mode":"specified","station_count":len(cfg.stations),"planned_stations":cfg.stations,"stations":[]}
            gateway_cache_reused=False;gateway_key="";deployment_path=None
            if cfg.gateway_planning_enabled or cfg.gateway_planning_mode=="automatic":
                representative_rates=sorted(float(row.rate_gbps) if row.rate_gbps is not None else cfg.feeder_bandwidth_mhz*float(row.spectral_efficiency)/1000.0 for row in modcod_table)
                representative_channel_rate=representative_rates[len(representative_rates)//2] if representative_rates else cfg.feeder_bandwidth_mhz/1000.0
                station_channel_limit=cfg.gateway_max_antennas if cfg.gateway_planning_mode=="automatic" else max((int(site.get("channel_count",site.get("antenna_count",1))) for site in cfg.stations),default=1)
                effective_station_capacity=max(0.001,representative_channel_rate*station_channel_limit)
                planning_demand=cfg.traffic_total_gbps*cfg.traffic_landing_percent/100.0
                if traffic_cache_connection is not None:
                    demand_samples=sorted({round(i*(total_frames-1)/max(1,min(61,total_frames)-1)) for i in range(min(61,total_frames))})
                    traffic_source=traffic_cache_blobs if traffic_cache_blobs is not None else traffic_cache_connection
                    planning_demand=max((sum(float(row[1]) for row in read_traffic_cache_frame(traffic_source,index)[1]) for index in demand_samples),default=cfg.traffic_total_gbps)*cfg.traffic_landing_percent/100.0
                capacity_target=planning_demand*(1.0+max(0.0,cfg.planning_capacity_reserve_percent)/100.0)
                gateway_spec={"cache_version":12,"algorithm_version":14,"orbit_key":cache_key,"traffic_key":traffic_key,
                    "orbit":{"source":cfg.source,"shells":cfg.walker_shells,"count":len(satellites),"planes":cfg.planes,
                        "layout":cfg.walker_layout,"altitude_km":cfg.altitude_km,"inclination_deg":cfg.inclination_deg,
                        "eccentricity":cfg.eccentricity,"arg_perigee_deg":cfg.arg_perigee_deg,"duration_s":cfg.duration_s,"step_s":cfg.step_s},
                    "mode":cfg.gateway_planning_mode,"specified_stations":cfg.stations if cfg.gateway_planning_mode=="specified" else [],
                    "min_elevation_deg":cfg.min_elevation_deg,"max_gsl_km":cfg.max_gsl_km,
                    "minimum_sites":cfg.gateway_min_sites,"maximum_sites":cfg.gateway_max_sites,"redundancy":cfg.gateway_redundancy,"maximum_antennas":cfg.gateway_max_antennas,
                    "feeder_bandwidth_mhz":cfg.feeder_bandwidth_mhz,"feeder_frequency_ghz":cfg.feeder_frequency_ghz,"feeder_rolloff":cfg.feeder_rolloff,"satellite_eirp_dbw":cfg.satellite_eirp_dbw,"gateway_gt_dbk":cfg.gateway_gt_dbk,"gateway_array_loss_db":cfg.gateway_array_loss_db,"snr_margin_db":cfg.snr_margin_db,"modcod_table":[[row.name,row.minimum_snr_db,row.spectral_efficiency,row.rate_gbps] for row in modcod_table],
                    "geo_interference":{"enabled":cfg.geo_interference_enabled,"satellite_count":cfg.geo_satellite_count,"center_longitude_deg":cfg.geo_center_longitude_deg,
                        "longitude_spacing_deg":cfg.geo_longitude_spacing_deg,"altitude_km":cfg.geo_altitude_km,"i_over_n_db":cfg.gso_i_over_n_db,"protection_angle_deg":cfg.gso_protection_angle_deg},
                    "traffic":{"enabled":cfg.traffic_enabled,"grid_hash":traffic_source_signature,"outside_china_percent":cfg.traffic_outside_china_percent,
                        "total_gbps":cfg.traffic_total_gbps,"dense_percentile":cfg.traffic_dense_percentile,"dense_max_satellites":cfg.traffic_dense_max_satellites,
                        "random_sigma":cfg.traffic_random_sigma,"cluster_radius_km":cfg.traffic_cluster_radius_km},
                    "traffic_landing_percent":cfg.traffic_landing_percent,"planning_demand_gbps":round(planning_demand,9),
                    "planning_capacity_reserve_percent":round(cfg.planning_capacity_reserve_percent,6),
                    "planning_capacity_target_gbps":round(capacity_target,9),
                    "rain":{"enabled":cfg.rain_enabled,"sense_sigma":cfg.rain_sense_sigma,
                        "forecast_hours":cfg.rain_forecast_hours,"use_p90":cfg.rain_use_p90},
                    "effective_station_capacity_gbps":round(effective_station_capacity,9),"traffic_cell_count":len(traffic_cells)}
                gateway_key=hashlib.sha256(json.dumps(gateway_spec,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()[:24]
                gateway_root=cache_root/"gateways";gateway_root.mkdir(parents=True,exist_ok=True)
                deployment_path=gateway_root/f"{gateway_key}.json"
                if deployment_path and deployment_path.is_file():
                    try:
                        cached_deployment=json.loads(deployment_path.read_text(encoding="utf-8"))
                        if cached_deployment.get("cache_spec")==gateway_spec and cached_deployment.get("planned_stations"):
                            gateway_deployment=cached_deployment;gateway_cache_reused=True
                    except (OSError,ValueError,TypeError):
                        gateway_cache_reused=False
                if gateway_cache_reused:
                    self.progress.emit(98,"准备阶段 4/4：已复用场景信关站规划缓存")
                else:
                    self.progress.emit(98,"准备阶段 4/4：正在计算固定信关站资源规划")
                    if cfg.gateway_planning_mode=="automatic":
                        gateway_deployment=plan_gateway_automatic(orbit_cache,cfg.min_elevation_deg,effective_station_capacity,
                            capacity_target,cfg.max_gsl_km,traffic_cells,cfg.gateway_max_sites,cfg.gateway_redundancy,cfg.gateway_max_antennas,
                            cfg.rain_enabled,cfg.rain_sense_sigma,cfg.rain_forecast_hours,cfg.rain_use_p90,
                            planner.config if planner is not None else None,minimum_sites=cfg.gateway_min_sites)
                    else:
                        gateway_deployment=plan_gateway_resources(cfg.stations,orbit_cache,cfg.min_elevation_deg,
                            effective_station_capacity,capacity_target,cfg.max_gsl_km,traffic_cells,
                            cfg.rain_enabled,cfg.rain_sense_sigma,cfg.rain_forecast_hours,cfg.rain_use_p90,
                            planner.config if planner is not None else None)
                    for station_metric in gateway_deployment.get("stations",[]):
                        share=float(station_metric.get("traffic_share",0.0))
                        target_share=capacity_target*share;service_share=planning_demand*share
                        station_metric["assigned_demand_gbps"]=round(service_share,3)
                        station_metric["capacity_target_gbps"]=round(target_share,3)
                        station_metric["reserve_capacity_gbps"]=round(max(0.0,target_share-service_share),3)
                    gateway_deployment.update(effective_station_radio_capacity_gbps=round(effective_station_capacity,3),
                        representative_channel_rate_gbps=round(representative_channel_rate,3),radio_availability_factor=1.00,
                        service_demand_gbps=round(planning_demand,3),capacity_reserve_percent=round(cfg.planning_capacity_reserve_percent,3),
                        capacity_target_gbps=round(capacity_target,3),
                        cache_spec=gateway_spec,cache_created_at=datetime.now(timezone.utc).isoformat())
                planned_stations=gateway_deployment.get("planned_stations") or []
                if not planned_stations:raise RuntimeError("信关站资源规划失败，请检查预配置站点")
                for station in planned_stations:
                    station["frequency_ghz"]=cfg.feeder_frequency_ghz
                    station["simulation_start_utc"]=cfg.simulation_start_utc
                    station["rain_grade"]=next((site.get("rain_grade") for site in cfg.stations if site.get("name")==station.get("name")),None)
                cfg.stations=planned_stations
                if cfg.rain_source in ("imerg_csv","weather_forecast") and cfg.rain_enabled:
                    install_station_forecast(cfg.stations,cfg.weather_forecast,cfg.duration_s)
                if planner is not None:planner.stations=list(planned_stations)
                if deployment_path and not gateway_cache_reused:
                    deployment_path.parent.mkdir(parents=True,exist_ok=True);temporary_deployment=deployment_path.with_suffix(".building.json")
                    temporary_deployment.write_text(json.dumps(gateway_deployment,ensure_ascii=False,indent=2),encoding="utf-8");temporary_deployment.replace(deployment_path)
            rain_model_key="";rain_model_path="";rain_cache_reused=False
            if cfg.rain_enabled:
                forecast_signature=(hashlib.sha256(json.dumps({"start_iso":cfg.weather_forecast.get("start_iso"),"stations":cfg.weather_forecast.get("stations")},sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest() if cfg.rain_source in ("imerg_csv","weather_forecast") else "")
                rain_model_spec={"cache_version":24,"source":cfg.rain_source,"forecast_signature":forecast_signature,
                                 "simulation_start_utc":cfg.simulation_start_utc if cfg.rain_source=="geographic_auto" else None,
                                 "duration_s":cfg.duration_s,"step_s":cfg.step_s,
                                 "stations":[{key:site.get(key) for key in ("lat","lon","alt","frequency_ghz",
                                              "polarization_tilt_deg","rain_rate_001_mmh","rain_height_km","rain_rate_mmh",
                                              "representative_rain_rate_mmh","rain_grade","rain_cell_radius_km","forecast_rain_scale") if key in site} for site in cfg.stations]}
                rain_model_key=hashlib.sha256(json.dumps(rain_model_spec,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
                rain_root=cache_root/"rain";rain_root.mkdir(parents=True,exist_ok=True)
                model_file=rain_root/f"model_{rain_model_key}.json";rain_model_path=str(model_file)
                if model_file.is_file():
                    try:rain_cache_reused=json.loads(model_file.read_text(encoding="utf-8")).get("spec")==rain_model_spec
                    except (OSError,ValueError,TypeError):pass
                if not rain_cache_reused:
                    temporary_model=model_file.with_suffix(".building.json")
                    temporary_model.write_text(json.dumps({"spec":rain_model_spec,"weather_input":cfg.weather_forecast if cfg.rain_source in ("imerg_csv","weather_forecast") else None},ensure_ascii=False,separators=(",",":")),encoding="utf-8")
                    temporary_model.replace(model_file)
            geo_satellites=[]
            if cfg.geo_interference_enabled:
                offset=(cfg.geo_satellite_count-1)/2
                geo_satellites=[{"id":index,"name":f"GEO-{index+1:02d}","longitude_deg":round(cfg.geo_center_longitude_deg+(index-offset)*cfg.geo_longitude_spacing_deg,4),"altitude_km":cfg.geo_altitude_km} for index in range(cfg.geo_satellite_count)]
            aggregate_i_over_n_db=(cfg.gso_i_over_n_db+10*math.log10(max(1,cfg.geo_satellite_count))) if cfg.geo_interference_enabled else None
            gso_penalty_db=10*math.log10(1+10**(aggregate_i_over_n_db/10)) if aggregate_i_over_n_db is not None else 0.0
            scenario_basic=Path(cfg.scenario_directory)/"base_data"
            scenario_basic.mkdir(parents=True,exist_ok=True)
            if cfg.rain_source in ("imerg_csv","weather_forecast"):
                (scenario_basic/"weather_input.json").write_text(json.dumps(cfg.weather_forecast,ensure_ascii=False,indent=2),encoding="utf-8")
            asset_manifest={"asset_type":"basic_data_references","cache_version":1,
                "tle":{"key":tle_asset_hash[:24],"path":str(shared_tle_asset),"scenario_file":str(tle_asset)},
                "topology":{"key":topology_key,"path":str(topology_path),"reused":topology_cache_reused},
                "orbit":{"key":cache_key,"path":orbit_cache_path,"reused":orbit_cache_reused},
                "traffic":{"key":traffic_key,"path":traffic_cache_path,"reused":traffic_cache_reused},
                "gateways":{"key":gateway_key,"path":str(deployment_path) if deployment_path else "","reused":gateway_cache_reused}}
            asset_manifest["rain"]={"key":rain_model_key,"path":rain_model_path,"reused":rain_cache_reused,
                                    "model":("IMERG 历史半小时降水与逐链路雨衰" if cfg.rain_source=="imerg_csv" else "天气预报与逐链路雨衰") if cfg.rain_source in ("imerg_csv","weather_forecast") else "空间雨强场与逐链路雨衰"}
            asset_manifest["isl_model"]={"key":isl_model_key,"path":str(isl_model_file),"reused":isl_model_reused}
            (scenario_basic/"basic_assets_manifest.json").write_text(json.dumps(asset_manifest,ensure_ascii=False,indent=2),encoding="utf-8")
            self.progress.emit(98, f"准备阶段 4/4：正在建立 {total_frames:,} 个时间点的时间轴和场景描述")
            self.prepared.emit({"satellite_count": len(satellites), "planes": cfg.planes,
                "per_plane": per_plane, "frames": total_frames, "epoch": epoch.isoformat(),
                "walker_mode": cfg.walker_mode, "walker_shells": shell_runs,
                "orbit_cache": bool(orbit_cache is not None), "orbit_cache_path": orbit_cache_path,"orbit_cache_reused":orbit_cache_reused,
                "topology_cache_path":str(topology_path),"topology_cache_reused":topology_cache_reused,
                "isl_model_path":str(isl_model_file),"isl_model_reused":isl_model_reused,
                "orbit_cache_size_mb": round(orbit_cache_bytes/1024/1024,1) if orbit_cache is not None else 0,
                "traffic_cache": bool(traffic_cache_connection is not None),"traffic_cache_path":traffic_cache_path,"traffic_cache_reused":traffic_cache_reused,
                "gateway_cache_reused":gateway_cache_reused,
                "rain_cache_reused":rain_cache_reused,
                "rain_model_path":rain_model_path,
                "geo_interference_enabled":cfg.geo_interference_enabled,"geo_satellites":geo_satellites,
                "gso_i_over_n_db":cfg.gso_i_over_n_db,"gso_aggregate_i_over_n_db":round(aggregate_i_over_n_db,3) if aggregate_i_over_n_db is not None else None,
                "gso_interference_penalty_db":round(gso_penalty_db,3),"gso_protection_angle_deg":cfg.gso_protection_angle_deg,
                "traffic_cache_preloaded":bool(traffic_cache_blobs is not None),"traffic_cache_compressed_mb":round(compressed_bytes/1024/1024,1),
                "traffic_update_period_s":traffic_update_period_s,"traffic_keyframe_count":traffic_keyframe_count,
                "satellite_labels": satellite_labels,
                "tle_asset_path":str(tle_asset),"tle_asset_hash":tle_asset_hash,
                "constellation_cache_reused":constellation_cache_reused if cfg.source=="walker" else False,
                "step_s": cfg.step_s,
                "latitude_limit": cfg.latitude_limit_deg, "stations": cfg.stations,
                "min_elevation_deg": cfg.min_elevation_deg, "max_gsl_km": cfg.max_gsl_km,
                "isl_pattern": cfg.isl_pattern,
                "isl_candidate_count": len(candidates),
                "seam_candidate_count": len(seam_candidates),
                "walker_layout": cfg.walker_layout,
                "seam_enabled": cfg.seam_enabled, "seam_after_plane": cfg.seam_after_plane,
                "center_plane": cfg.center_plane, "display_plane_count": cfg.display_plane_count,
                "perigee_altitude_km": perigee_altitude_km if cfg.source == "walker" else None,
                "apogee_altitude_km": apogee_altitude_km if cfg.source == "walker" else None,
                "traffic_enabled": cfg.traffic_enabled,
                "traffic_cell_count": len(traffic_cells),
                "traffic_cells": [[cell.cell_id,round(cell.latitude_deg,6),round(cell.longitude_deg,6)] for cell in traffic_cells],
                "traffic_outside_china_percent": cfg.traffic_outside_china_percent,
                "traffic_total_gbps": cfg.traffic_total_gbps,
                "traffic_cluster_radius_km": cfg.traffic_cluster_radius_km,
                "planning_enabled": cfg.planning_enabled,
                "gateway_deployment":gateway_deployment,
                "planning_period_s": cfg.planning_period_s,
                "planning_horizon_s":cfg.planning_horizon_s,
                "planning_slot_s":cfg.planning_slot_s,
                "fast_evaluation_period_s":cfg.fast_evaluation_period_s,
                "fast_adjust_period_s":cfg.fast_adjust_period_s,
                "route_update_period_s":cfg.route_update_period_s,
                "planning_freeze_window_s":cfg.planning_freeze_window_s,
                "feeder_bandwidth_mhz": cfg.feeder_bandwidth_mhz,"feeder_frequency_ghz":cfg.feeder_frequency_ghz,"feeder_rolloff":cfg.feeder_rolloff,"satellite_eirp_dbw":cfg.satellite_eirp_dbw,
                "snr_margin_db": cfg.snr_margin_db,
                "capacity_threshold_percent": cfg.capacity_threshold_percent,
                "switching_loss_percent": cfg.switching_loss_percent,
                "modcod_table": [[row.name, row.minimum_snr_db, row.spectral_efficiency, row.rate_gbps]
                                  for row in modcod_table],
                "layers": {"satellites": cfg.show_satellites, "same": cfg.show_same_isl,
                           "cross": cfg.show_cross_isl, "gsl": cfg.show_gsl,
                           "motion": cfg.show_motion, "labels": cfg.show_labels}})
            self.progress.emit(100, f"准备完成：{len(satellites):,}颗卫星，{len(candidates):,}条ISL候选，{total_frames:,}个时间点；即将自动播放")
            observer = ephem.Observer(); observer.lat = "0"; observer.lon = "0"; observer.elevation = 0
            executor=ThreadPoolExecutor(max_workers=3,thread_name_prefix="frame-calc")
            diagnostic_peak=None;diagnostic_bucket=None;diagnostic_future=None
            next_frame=0;next_due=time.perf_counter();first_frame_submitted=False;gc_was_enabled=gc.isenabled()
            while not self._stop.is_set():
                with self._control_lock:
                    paused = self._paused
                    requested_frame=self._seek_target
                    self._seek_target=None
                    strategy_request=self._planning_strategy_request
                    self._planning_strategy_request=None
                    selection_request=self._planning_selection_request
                    self._planning_selection_request=None
                    feeder_link_mode_request=self._feeder_link_mode_request
                    self._feeder_link_mode_request=None
                    reserve_request=self._planning_reserve_request
                    self._planning_reserve_request=None
                    slew_request=self._planning_slew_request
                    self._planning_slew_request=None
                    antenna_switch_request=self._antenna_switch_request
                    self._antenna_switch_request=None
                    scheduling_request=self._scheduling_request
                    self._scheduling_request=None
                    offline_requested=self._offline_plan_requested
                    self._offline_plan_requested=False
                    offline_grade=self._offline_grade
                if requested_frame is not None:
                    if diagnostic_peak is not None:
                        if diagnostic_future is None or diagnostic_future.done():
                            diagnostic_future=executor.submit(_record_route_gap_diagnostic,diagnostic_path,diagnostic_peak)
                        else:append_diagnostic(diagnostic_path,"route_gap_analysis_skipped",frame=diagnostic_peak["frame"],reason="seek_previous_analysis_running")
                    diagnostic_peak=None;diagnostic_bucket=None
                    self.completed_naturally=False
                    next_frame=max(0,min(total_frames-1,int(requested_frame)))
                    next_due=time.perf_counter();first_frame_submitted=False
                    self._installed_offline_key=None
                    self._pointing_audit_previous.clear()
                    if planner is not None:
                        planner.state=type(planner.state)()
                    append_diagnostic(diagnostic_path,"simulation_seek",frame=next_frame,
                                      sim_time_s=round(next_frame*cfg.step_s,6))
                if strategy_request is not None and planner is not None:
                    planner.config.capacity_weight,planner.config.delay_weight=strategy_request
                    planner.state.plans=[];planner.state.execution_plan=None;planner.state.last_result=None
                    planner.state.generated_at_s=-math.inf
                    append_diagnostic(diagnostic_path,"planning_strategy_applied",frame=next_frame,
                        capacity_weight=round(strategy_request[0],6),delay_weight=round(strategy_request[1],6),
                        delay_reference_ms=round(planner.config.delay_reference_ms,6),forces_replan=True)
                if selection_request is not None and planner is not None:
                    planner.config.selection_strategy=selection_request
                    planner.config.rain_field="forecast" if cfg.rain_source in ("imerg_csv","weather_forecast") else "synthetic_field"
                    if not cfg.modcod_table_path:
                        planner.config.modcod_table=S2_AND_S2X_MODCOD_TABLE if selection_request=="slot_tracking" else DEFAULT_MODCOD_TABLE
                    planner.state.plans=[];planner.state.execution_plan=None;planner.state.last_result=None
                    planner.state.generated_at_s=-math.inf
                if feeder_link_mode_request is not None and planner is not None:
                    planner.config.feeder_link_mode=feeder_link_mode_request
                    planner.state.plans=[];planner.state.execution_plan=None;planner.state.last_result=None
                    planner.state.generated_at_s=-math.inf
                if reserve_request is not None and planner is not None:planner.config.capacity_reserve_ratio=reserve_request
                if slew_request is not None and planner is not None:planner.config.max_slot_pointing_change_deg=slew_request
                if antenna_switch_request is not None and planner is not None:
                    (planner.config.antenna_steering_type,planner.config.antenna_az_slew_deg_s,
                     planner.config.antenna_el_slew_deg_s,planner.config.antenna_acquisition_s,
                     planner.config.electronic_switch_ms,planner.config.antenna_switch_window_s,
                     planner.config.electronic_scan_from_zenith_deg,
                     planner.config.antenna_az_accel_deg_s2,planner.config.antenna_el_accel_deg_s2)=antenna_switch_request
                if scheduling_request is not None and planner is not None:
                    planner.config.fast_evaluation_period_s,planner.config.fast_adjust_period_s,planner.config.route_update_period_s,planner.config.freeze_window_s,planner.config.capacity_threshold_ratio,planner.config.switching_loss_ratio=scheduling_request
                if offline_requested and planner is not None:
                    if self._stop.is_set():return
                    grades=(("历史降水",None),) if cfg.rain_source=="imerg_csv" else (("天气预报",None),) if cfg.rain_source=="weather_forecast" else (("站点配置",None),)
                    expected_plans=2*len(grades);catalog=[];planning_interval_s=300
                    offline_spec={"cache_version":45,"algorithm_version":62,"candidate_label_cost":"isl_plus_gsl_v1","max_isl_km":cfg.max_isl_km,"latitude_limit_deg":cfg.latitude_limit_deg,"isl_pattern":cfg.isl_pattern,"seam_enabled":cfg.seam_enabled,"seam_after_plane":cfg.seam_after_plane,"fixed_feeder_visibility":"sampled_full_300s_v1","planning_traffic_sampling":"six_samples_mean_spatial_peak_total_v1","capacity_safe_latency":"local_self_first_v2","delay_score":"smooth_15ms_v1","planning_exit_limit":8,"objective_formula":"capacity_then_delay_lexicographic_v1","delay_diversity":"none","gateway_channel_capacity_gbps":2.0,"feeder_selection":"capacity_first_spatial_diversity_v1","feeder_min_separation_deg":8.0,"feeder_diversity_target_deg":25.0,"rain_attenuation_model":"station_series_p618_effective_path_v1" if cfg.rain_source in ("imerg_csv","weather_forecast") else "synthetic_spatial_path_v5_station_grade","joint_link_repair":"delivery_first_single_pass_v1","orbit_key":cache_key,"traffic_key":traffic_key,
                        "gateway_cache_version":(gateway_deployment.get("cache_spec") or {}).get("cache_version",0),"station_signature":[[s.get("name"),s.get("lat"),s.get("lon"),s.get("channel_count"),s.get("antenna_count"),s.get("rain_grade")] for s in cfg.stations],
                        "duration_s":600,"planning_interval_s":planning_interval_s,
                        "capacity_weight":round(planner.config.capacity_weight,6),"delay_weight":round(planner.config.delay_weight,6),
                        "capacity_reserve_ratio":round(planner.config.capacity_reserve_ratio,6),"traffic_landing_ratio":round(planner.config.traffic_landing_ratio,6),
                        "bandwidth_mhz":planner.config.bandwidth_mhz,"snr_margin_db":planner.config.snr_margin_db,"frequency_ghz":planner.config.feeder_frequency_ghz,"rolloff":planner.config.feeder_rolloff,"satellite_eirp_dbw":planner.config.satellite_eirp_dbw,"gateway_gt_dbk":planner.config.gateway_gt_dbk,"gateway_array_loss_db":planner.config.gateway_array_loss_db,
                        "modcod":[[row.name,row.minimum_snr_db,row.spectral_efficiency,row.rate_gbps] for row in planner.config.modcod_table],
                        "priority_regions":list(planner.config.priority_task_regions),
                        "gso":[planner.config.geo_interference_enabled,planner.config.geo_satellite_count,planner.config.gso_i_over_n_db,planner.config.gso_protection_angle_deg],
                        "priority_routing_version":6}
                    offline_spec["tle_asset_hash"]=tle_asset_hash
                    offline_spec.update(topology_key=topology_key,rain_model_key=rain_model_key,min_elevation_deg=cfg.min_elevation_deg,max_gsl_km=cfg.max_gsl_km,
                        rain_model=[cfg.rain_enabled,cfg.rain_source],
                        geo_geometry=[cfg.geo_center_longitude_deg,cfg.geo_longitude_spacing_deg,cfg.geo_altitude_km])
                    if planner.config.selection_strategy=="window_margin":offline_spec.update(cache_version=44,algorithm_version=60,objective_formula="weighted_window_mean_capacity_delay_v4",selection_strategy="window_margin",window_sampling="six_points_mean_and_min_rate_v1")
                    if planner.config.selection_strategy=="slot_tracking":offline_spec.update(cache_version=103,algorithm_version=125,selection_strategy="slot_tracking",slot_seconds=60,transition_route_seconds=15,max_slot_pointing_change_deg=planner.config.max_slot_pointing_change_deg,antenna_steering=[planner.config.antenna_steering_type,planner.config.antenna_az_slew_deg_s,planner.config.antenna_el_slew_deg_s,planner.config.antenna_acquisition_s,planner.config.electronic_switch_ms,planner.config.antenna_switch_window_s,planner.config.electronic_scan_from_zenith_deg,planner.config.antenna_az_accel_deg_s2,planner.config.antenna_el_accel_deg_s2],standby_rf_transfer_s=planner.config.standby_rf_transfer_s,antenna_matching="optimizer_first_handover_v7",regional_landing="bounded_end_to_end_delay_v2",modcod_standard="DVB-S2+S2X_normal_frames")
                    offline_spec["feeder_link_mode"]=planner.config.feeder_link_mode
                    offline_spec["priority_routing_version"]="hotspot_hops_shell_v2"
                    offline_spec_hash=hashlib.sha256(json.dumps(offline_spec,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
                    planning_root=cache_root/"planning";planning_root.mkdir(parents=True,exist_ok=True)
                    offline_cache_path=planning_root/f"{offline_spec_hash[:24]}.json"
                    cached_statistics={}
                    def record_offline_asset(cache_reused,statistics):
                        if not offline_cache_path:return
                        scenario_basic=Path(cfg.scenario_directory)/"base_data" if cfg.scenario_directory else offline_cache_path.parent
                        scenario_basic.mkdir(parents=True,exist_ok=True)
                        scenario_copy=scenario_basic/"offline_plans.json"
                        if scenario_copy!=offline_cache_path:shutil.copy2(offline_cache_path,scenario_copy)
                        manifest_path=scenario_basic/"basic_assets_manifest.json"
                        try:manifest=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
                        except (OSError,ValueError,TypeError):manifest={}
                        manifest["offline_planning"]={"file":scenario_copy.name,"shared_cache_path":str(offline_cache_path),"planning_spec_hash":offline_spec_hash,
                            "plan_count":len(catalog),"cache_reused":bool(cache_reused),**statistics}
                        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
                    if offline_cache_path and offline_cache_path.is_file():
                        try:
                            cached_offline=json.loads(offline_cache_path.read_text(encoding="utf-8"))
                            cached_spec=cached_offline.get("spec") or {}
                            cached_spec_hash=cached_offline.get("planning_spec_hash") or hashlib.sha256(json.dumps(cached_spec,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
                            if cached_spec_hash==offline_spec_hash and len(cached_offline.get("plans",[]))==expected_plans:
                                catalog=cached_offline["plans"];cached_statistics=cached_offline.get("statistics") or {}
                        except (OSError,ValueError,TypeError):catalog=[]
                    if catalog:
                        if self._stop.is_set():return
                        batch_total_ms=float(cached_statistics.get("total_calculation_ms",catalog[0].get("batch_total_calculation_ms",sum(float(p.get("calculation_ms",0)) for p in catalog))))
                        for plan in catalog:plan["batch_total_calculation_ms"]=batch_total_ms;plan["planning_cache_reused"]=True;plan["planning_spec_hash"]=offline_spec_hash
                        record_offline_asset(True,{"total_calculation_ms":batch_total_ms,"average_calculation_ms":float(cached_statistics.get("average_calculation_ms",0)),"maximum_calculation_ms":float(cached_statistics.get("maximum_calculation_ms",0))})
                        self._offline_catalog=catalog;self._installed_offline_key=None
                        if self.result_store is not None:self.result_store.set_metadata("offline_plans",catalog)
                        self._write_plan_pointing_audit(catalog)
                        self.offline_planning_ready.emit(catalog);self.progress.emit(100,f"离线规划：参数未变化，已直接加载{len(catalog)}个缓存方案")
                        append_diagnostic(diagnostic_path,"offline_planning_cache_loaded",plan_count=len(catalog),planning_interval_s=planning_interval_s)
                        continue
                    planning_started=time.perf_counter();self.progress.emit(1,f"离线规划：正在生成{expected_plans}个规划方案")
                    previous_slot_plan_by_grade={}
                    for epoch_index,plan_time in enumerate(range(0,600,planning_interval_s)):
                        if self._stop.is_set():return
                        frame_at=min(total_frames-1,max(0,round(plan_time/cfg.step_s)))
                        cached=np.asarray(orbit_cache[frame_at]);count=len(satellites)
                        position_array=np.empty((count,5),dtype=np.float64);position_array[:,0]=np.arange(count);position_array[:,1]=satellite_planes;position_array[:,2:4]=np.round(cached[:,0:2],6);position_array[:,4]=np.round(cached[:,2],1)
                        plan_positions=position_array.tolist()
                        for row in plan_positions:row[0]=int(row[0]);row[1]=int(row[1])
                        coordinates=np.asarray(cached[:,3:6]);edge_array=candidate_array;a_idx=edge_array[:,0];b_idx=edge_array[:,1];kinds=edge_array[:,2];point_a=coordinates[a_idx];delta=coordinates[b_idx]-point_a;distance_sq=np.einsum("ij,ij->i",delta,delta)
                        valid=np.ones(len(edge_array),dtype=bool)
                        if cfg.max_isl_km>0:valid&=distance_sq<=(cfg.max_isl_km*1000)**2
                        latitude=cached[:,0];valid&=(kinds==0)|((np.abs(latitude[a_idx])<=cfg.latitude_limit_deg)&(np.abs(latitude[b_idx])<=cfg.latitude_limit_deg))
                        denominator=np.maximum(distance_sq,1.0);closest_t=np.clip(-np.einsum("ij,ij->i",point_a,delta)/denominator,0.0,1.0);closest=point_a+closest_t[:,None]*delta;valid&=np.einsum("ij,ij->i",closest,closest)>EARTH_RADIUS_M**2
                        plan_links=edge_array[valid].tolist();plan_gsls,_=compute_gsl_rows(coordinates,cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                        if planner.config.selection_strategy=="slot_tracking":
                            traffic_source=traffic_cache_blobs if traffic_cache_blobs is not None else traffic_cache_connection
                            slot_inputs=[]
                            for slot_offset in range(0,300,60):
                                slot_time=plan_time+slot_offset
                                slot_frame=min(total_frames-1,max(0,round(slot_time/cfg.step_s)))
                                slot_cached=np.asarray(orbit_cache[slot_frame]);slot_xyz=slot_cached[:,3:6]
                                slot_positions=[[int(sid),int(satellite_planes[sid]),float(slot_cached[sid,0]),float(slot_cached[sid,1]),float(slot_cached[sid,2])] for sid in range(count)]
                                slot_a=slot_xyz[a_idx];slot_delta=slot_xyz[b_idx]-slot_a
                                slot_distance_sq=np.einsum("ij,ij->i",slot_delta,slot_delta)
                                slot_valid=np.ones(len(edge_array),dtype=bool)
                                if cfg.max_isl_km>0:slot_valid&=slot_distance_sq<=(cfg.max_isl_km*1000)**2
                                slot_lat=slot_cached[:,0]
                                slot_valid&=(kinds==0)|((np.abs(slot_lat[a_idx])<=cfg.latitude_limit_deg)&(np.abs(slot_lat[b_idx])<=cfg.latitude_limit_deg))
                                slot_nearest=np.clip(-np.einsum("ij,ij->i",slot_a,slot_delta)/np.maximum(slot_distance_sq,1.),0.,1.)
                                slot_closest=slot_a+slot_nearest[:,None]*slot_delta
                                slot_valid&=np.einsum("ij,ij->i",slot_closest,slot_closest)>EARTH_RADIUS_M**2
                                slot_links=edge_array[slot_valid].tolist()
                                slot_gsls,_=compute_gsl_rows(slot_xyz,cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                                end_time=min(slot_time+59,int(cfg.duration_s)-1);end_frame=min(total_frames-1,max(0,round(end_time/cfg.step_s)))
                                end_gsls,_=compute_gsl_rows(np.asarray(orbit_cache[end_frame])[:,3:6],cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                                end_pairs={(int(g),int(s)):float(e) for g,s,e in end_gsls}
                                next_end_frame=min(total_frames-1,max(0,round(min(slot_time+119,cfg.duration_s-cfg.step_s)/cfg.step_s)))
                                next_end_gsls,_=compute_gsl_rows(np.asarray(orbit_cache[next_end_frame])[:,3:6],cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                                next_slot_visible_pairs={(int(g),int(s)) for g,s,_e in next_end_gsls}
                                slot_gsls=[[g,s,min(float(e),end_pairs[(int(g),int(s))])]
                                    for g,s,e in slot_gsls if (int(g),int(s)) in end_pairs]
                                slot_grid,slot_traffic,_=read_traffic_cache_frame(traffic_source,slot_frame)
                                slot_regions=priority_traffic_by_region(slot_grid,cfg.priority_task_regions,slot_positions,slot_traffic)
                                slot_priority=priority_traffic_by_satellite(slot_grid,cfg.priority_task_regions,include_hotspots=True)
                                slot_traffic_by_satellite={int(row[0]):float(row[1]) for row in slot_traffic}
                                slot_priority={sid:min(amount,slot_traffic_by_satellite.get(sid,amount)) for sid,amount in slot_priority.items()}
                                # Use the same four traffic samples as the phase plan
                                # when selecting feeders, without changing actual demand.
                                forecast_traffic={};forecast_priority={};forecast_samples=[]
                                for sample_offset in (0,15,30,45):
                                    sample_frame=min(total_frames-1,max(0,round((slot_time+sample_offset)/cfg.step_s)))
                                    sample_grid,sample_traffic,_=read_traffic_cache_frame(traffic_source,sample_frame)
                                    sample_by_satellite={int(row[0]):max(0.,float(row[1])) for row in sample_traffic}
                                    forecast_samples.append(sample_by_satellite)
                                    sample_priority=priority_traffic_by_satellite(sample_grid,cfg.priority_task_regions,include_hotspots=True)
                                    for sid,amount in sample_by_satellite.items():forecast_traffic[sid]=forecast_traffic.get(sid,0.)+amount/4.
                                    for sid,amount in sample_priority.items():
                                        sid=int(sid);forecast_priority[sid]=forecast_priority.get(sid,0.)+min(float(amount),sample_by_satellite.get(sid,0.))/4.
                                slot_inputs.append((slot_time,slot_positions,slot_links,slot_gsls,slot_traffic,slot_priority,slot_regions,next_slot_visible_pairs,forecast_traffic,forecast_priority,forecast_samples))
                            for grade,scenario_percentile in grades:
                                plan_started=time.perf_counter();slot_plans=[];previous_slot_plan=previous_slot_plan_by_grade.get(grade)
                                for slot_time,slot_positions,slot_links,slot_gsls,slot_traffic,slot_priority,slot_regions,next_slot_visible_pairs,forecast_traffic,forecast_priority,forecast_samples in slot_inputs:
                                    if self._stop.is_set():return
                                    # Check the actual one-second axis motion for
                                    # selected links.  Near zenith, a small LOS
                                    # change can demand a very large azimuth move.
                                    excluded_tracking_pairs=set();slot_generate_started=time.perf_counter()
                                    while True:
                                        feasible_gsls=[row for row in slot_gsls
                                            if (int(row[0]),int(row[1])) not in excluded_tracking_pairs]
                                        subplan=planner.generate(slot_time,slot_positions,slot_links,feasible_gsls,slot_traffic,
                                            rain_scenario_percentile=None,rain_grade=grade,commit=False,
                                            priority_traffic=slot_priority,priority_traffic_regions=slot_regions,
                                            previous_plan=previous_slot_plan,next_slot_visible_pairs=next_slot_visible_pairs,
                                            forecast_traffic=forecast_traffic,forecast_priority=forecast_priority,forecast_samples=forecast_samples)
                                        if planner.config.antenna_steering_type!="mechanical":break
                                        invalid=set()
                                        previous_antennas={(int(row["gateway"]),int(row["antenna_id"])):int(row["satellite"])
                                            for row in (previous_slot_plan or {}).get("links",[])
                                            if row.get("antenna_id") is not None}
                                        for link in subplan.get("links",[]):
                                            gateway=int(link["gateway"]);satellite=int(link["satellite"])
                                            station=cfg.stations[gateway];prior_pointing=None
                                            if slot_time>0 and previous_antennas.get((gateway,int(link["antenna_id"])))==satellite:
                                                prior_second=int(slot_time)-1
                                                prior_frame=min(total_frames-1,max(0,round(prior_second/cfg.step_s)))
                                                prior_row=orbit_cache[prior_frame][satellite]
                                                prior_pointing=_station_pointing(station,[satellite,int(satellite_planes[satellite]),
                                                    float(prior_row[0]),float(prior_row[1]),float(prior_row[2])])
                                            for second in range(int(slot_time),min(int(slot_time)+60,total_frames)):
                                                frame=min(total_frames-1,max(0,round(second/cfg.step_s)))
                                                orbit_row=orbit_cache[frame][satellite]
                                                pointing=_station_pointing(station,[satellite,int(satellite_planes[satellite]),
                                                    float(orbit_row[0]),float(orbit_row[1]),float(orbit_row[2])])
                                                if prior_pointing is not None:
                                                    az_change=abs((pointing["azimuth_deg"]-prior_pointing["azimuth_deg"]+180.)%360.-180.)
                                                    el_change=abs(pointing["pointing_elevation_deg"]-prior_pointing["pointing_elevation_deg"])
                                                    if (az_change>planner.config.antenna_az_slew_deg_s*(second-prior_second)+1e-9 or
                                                        el_change>planner.config.antenna_el_slew_deg_s*(second-prior_second)+1e-9):
                                                        invalid.add((gateway,satellite));break
                                                prior_pointing=pointing;prior_second=second
                                        invalid-=excluded_tracking_pairs
                                        if not invalid:break
                                        excluded_tracking_pairs.update(invalid)
                                    slot_generate_ms=(time.perf_counter()-slot_generate_started)*1000
                                    subplan["feeder_selection_traffic_sample_times_s"]=[float(slot_time+offset) for offset in (0,15,30,45)]
                                    subplan["feeder_selection_traffic_model"]="four_sample_mean"
                                    subplan["tracking_axis_rejected_pairs"]=len(excluded_tracking_pairs)
                                    subplan.update(id=f"offline_{grade}_{slot_time}",generation=len(catalog)+1,offline=True,
                                        valid_from_s=float(slot_time),valid_until_s=float(slot_time+60),rain_field=planner.config.rain_field,
                                        rain_scenario_percentile=None,rain_scenario_kind=("imerg_history_half_hour" if cfg.rain_source=="imerg_csv" else "weather_forecast_hourly") if cfg.rain_source in ("imerg_csv","weather_forecast") else "synthetic_multisite_rate_block30",
                                        visibility_sample_times_s=[slot_time,min(slot_time+59,int(cfg.duration_s)-1)],full_window_visibility_required=False,
                                        tle_asset="base_data/satellites.tles",tle_asset_hash=tle_asset_hash)
                                    previous_links=(previous_slot_plan or {}).get("links",[])
                                    if previous_links:
                                        station_geometry={}
                                        for gateway in {int(link["gateway"]) for link in previous_links}:
                                            station=cfg.stations[gateway]
                                            latitude=math.radians(float(station["lat"]));longitude=math.radians(float(station["lon"]))
                                            station_geometry[gateway]=(
                                                np.asarray(geodetic_to_ecef(station["lat"],station["lon"],station.get("alt",0.0))),
                                                np.asarray((math.cos(latitude)*math.cos(longitude),math.cos(latitude)*math.sin(longitude),math.sin(latitude))))
                                        visibility_deadlines={f'{int(link["gateway"])}:{int(link["antenna_id"])}':float(slot_time+60)
                                            for link in previous_links if link.get("antenna_id") is not None}
                                        for second in range(int(slot_time),min(int(slot_time+60),int(cfg.duration_s))):
                                            orbit_rows=orbit_cache[min(total_frames-1,max(0,round(second/cfg.step_s)))]
                                            for link in previous_links:
                                                antenna=link.get("antenna_id")
                                                if antenna is None:continue
                                                gateway=int(link["gateway"]);key=f'{gateway}:{int(antenna)}'
                                                if visibility_deadlines[key]<slot_time+60:continue
                                                offset=np.asarray(orbit_rows[int(link["satellite"])][3:6])-station_geometry[gateway][0]
                                                distance=float(np.linalg.norm(offset))
                                                elevation=math.degrees(math.asin(max(-1.,min(1.,float(np.dot(offset,station_geometry[gateway][1]))/max(distance,1.)))))
                                                if elevation+1e-9<cfg.min_elevation_deg or (cfg.max_gsl_km>0 and distance>cfg.max_gsl_km*1000):
                                                    visibility_deadlines[key]=float(second)
                                        subplan["old_feeder_visibility_deadline_s"]=visibility_deadlines
                                    def phase_topology(sample_time):
                                        frame=min(total_frames-1,max(0,round(sample_time/cfg.step_s)))
                                        sample=np.asarray(orbit_cache[frame]);xyz=sample[:,3:6]
                                        sample_positions=[[int(sid),int(satellite_planes[sid]),float(sample[sid,0]),float(sample[sid,1]),float(sample[sid,2])] for sid in range(count)]
                                        pa=xyz[a_idx];delta=xyz[b_idx]-pa
                                        dsq=np.einsum("ij,ij->i",delta,delta)
                                        valid=np.ones(len(edge_array),dtype=bool)
                                        if cfg.max_isl_km>0:valid&=dsq<=(cfg.max_isl_km*1000)**2
                                        lat=sample[:,0]
                                        valid&=(kinds==0)|((np.abs(lat[a_idx])<=cfg.latitude_limit_deg)&(np.abs(lat[b_idx])<=cfg.latitude_limit_deg))
                                        nearest=np.clip(-np.einsum("ij,ij->i",pa,delta)/np.maximum(dsq,1.),0.,1.)
                                        closest=pa+nearest[:,None]*delta
                                        valid&=np.einsum("ij,ij->i",closest,closest)>EARTH_RADIUS_M**2
                                        visible,_=compute_gsl_rows(xyz,cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                                        sample_grid,sample_traffic,_=read_traffic_cache_frame(traffic_source,frame)
                                        sample_demands={int(row[0]):float(row[1])*planner.config.traffic_landing_ratio
                                            for row in sample_traffic if float(row[1])>0.}
                                        priority_raw=priority_traffic_by_satellite(sample_grid,cfg.priority_task_regions,include_hotspots=True)
                                        sample_priority={int(sid):min(sample_demands.get(int(sid),0.),float(amount)*planner.config.traffic_landing_ratio)
                                            for sid,amount in priority_raw.items() if int(sid) in sample_demands and float(amount)>0.}
                                        sample_regions=priority_traffic_by_region(sample_grid,cfg.priority_task_regions,sample_positions,sample_traffic)
                                        return (sample_positions,edge_array[valid].tolist(),
                                            {(int(g),int(s)):float(e) for g,s,e in visible},sample_demands,sample_priority,sample_regions)
                                    planner.prepare_transition_routes(subplan,previous_slot_plan,slot_positions,slot_links,slot_regions,phase_topology)
                                    append_diagnostic(diagnostic_path,"offline_slot_timing",slot_time_s=slot_time,grade=grade,generate_ms=round(slot_generate_ms,3),transition_ms=subplan.get("transition_preparation_ms",0.),transition_phase_cache_hits=subplan.get("transition_phase_cache_hits",0))
                                    # Store one-second target pointing for the selected
                                    # antenna only. Include the planned physical slew
                                    # from the old satellite to the new one.
                                    prior_antennas={(int(old["gateway"]),int(old["antenna_id"])):old
                                        for old in (previous_slot_plan or {}).get("links",[])
                                        if old.get("antenna_id") is not None}
                                    switch_starts=planner._slot_switch_starts(subplan,previous_slot_plan)
                                    trace_links={(int(link["gateway"]),int(link["antenna_id"])):link
                                        for link in subplan.get("links",[]) if link.get("antenna_id") is not None}
                                    traces={f"{gateway}:{antenna}":[] for gateway,antenna in trace_links}
                                    for trace_second in range(int(slot_time),min(int(slot_time+60),int(cfg.duration_s))):
                                        frame=min(total_frames-1,max(0,round(trace_second/cfg.step_s)))
                                        orbit_rows=np.asarray(orbit_cache[frame])
                                        for key,link in trace_links.items():
                                            gateway,antenna=key;old=prior_antennas.get(key)
                                            new_sat=int(link["satellite"])
                                            new_row=orbit_rows[new_sat]
                                            new_point=_station_pointing(cfg.stations[gateway],
                                                [new_sat,int(satellite_planes[new_sat]),float(new_row[0]),
                                                 float(new_row[1]),float(new_row[2])])
                                            az=float(new_point["azimuth_deg"]);el=float(new_point["pointing_elevation_deg"])
                                            state="跟踪";start=switch_starts.get(key)
                                            if link.get("handover_from_antenna_id") is not None and start is not None:
                                                transfer_s=max(0.,float(link.get("estimated_switch_s") or 0.))
                                                state="备用天线转接中" if trace_second<start+transfer_s else "备用天线接入完成" if trace_second-1<start+transfer_s else "跟踪"
                                            if old is not None and int(old["satellite"])!=new_sat and start is not None:
                                                old_sat=int(old["satellite"]);old_row=orbit_rows[old_sat]
                                                old_point=_station_pointing(cfg.stations[gateway],
                                                    [old_sat,int(satellite_planes[old_sat]),float(old_row[0]),
                                                     float(old_row[1]),float(old_row[2])])
                                                duration=max(0.,float(link.get("estimated_switch_s") or 0.))
                                                if trace_second<start:
                                                    az=float(old_point["azimuth_deg"]);el=float(old_point["pointing_elevation_deg"])
                                                    state="旧星跟踪"
                                                elif trace_second<start+duration:
                                                    fraction=min(1.,(trace_second-start)/max(duration,1e-9))
                                                    old_az=float(old_point["azimuth_deg"])
                                                    az=(old_az+fraction*((az-old_az+180.)%360.-180.))%360.
                                                    el=float(old_point["pointing_elevation_deg"])+fraction*(el-float(old_point["pointing_elevation_deg"]))
                                                    state="切星中"
                                                elif trace_second-1<start+duration:
                                                    state="切星完成"
                                            traces[f"{gateway}:{antenna}"].append([trace_second,round(az,3),round(el,3),state])
                                    subplan["pointing_traces"]=traces
                                    if previous_slot_plan is not None:
                                        prepoints=previous_slot_plan.setdefault("standby_prepoints",[])
                                        for link in subplan.get("links",[]):
                                            start=link.get("prepoint_start_s");ready=link.get("prepoint_ready_s")
                                            if start is None or ready is None:continue
                                            prepoints.append({"gateway":int(link["gateway"]),
                                                "antenna_id":int(link["antenna_id"]),
                                                "satellite":int(link["satellite"]),
                                                "prepoint_start_s":float(start),"prepoint_ready_s":float(ready),
                                                "handover_from_antenna_id":link.get("handover_from_antenna_id"),
                                                "previous_satellite":link.get("previous_satellite")})
                                    for link in subplan.get("links",[]):
                                        name,line1,line2=tle_records[int(link["satellite"])]
                                        link["tle"]={"name":name,"line1":line1,"line2":line2}
                                    slot_plans.append(subplan)
                                    previous_slot_plan=subplan;previous_slot_plan_by_grade[grade]=subplan
                                    self.progress.emit(round(100*(len(catalog)+len(slot_plans)/len(slot_inputs))/expected_plans),
                                        f"逐时隙规划：方案 {len(catalog)+1}/{expected_plans}，时隙 {len(slot_plans)}/{len(slot_inputs)}")
                                plan=dict(slot_plans[0]);plan.update(id=f"offline_{grade}_{plan_time}",epoch_index=epoch_index,
                                    valid_from_s=float(plan_time),valid_until_s=float(plan_time+300),slot_plans=slot_plans,
                                    slot_s=60,slot_count=5,calculation_ms=round((time.perf_counter()-plan_started)*1000,3),
                                    total_capacity_gbps=round(sum(p["total_capacity_gbps"] for p in slot_plans)/5,6),
                                    slot_capacity_gbps=[p["total_capacity_gbps"] for p in slot_plans],
                                    rain_model_label=("IMERG 历史半小时降水 · 逐链路仰角" if cfg.rain_source=="imerg_csv" else "天气预报 · 逐链路仰角") if cfg.rain_source in ("imerg_csv","weather_forecast") else "多站点统计合成雨衰 · 逐链路仰角")
                                plan["slot_min_delivery_ratio"]=min(float(p.get("slot_min_delivery_ratio",1.)) for p in slot_plans)
                                plan["slot_max_delivery_gap_gbps"]=max(float(p.get("slot_max_delivery_gap_gbps",0.)) for p in slot_plans)
                                plan["slot_delivery_target_satisfied"]=all(p.get("slot_delivery_target_satisfied",False) for p in slot_plans)
                                worst_slot=min(slot_plans,key=lambda p:float(p.get("slot_min_delivery_ratio",1.)))
                                plan["slot_worst_phase_start_s"]=worst_slot.get("slot_worst_phase_start_s",plan_time)
                                catalog.append(plan)
                                self.progress.emit(round(100*len(catalog)/expected_plans),f"逐时隙规划：已完成 {len(catalog)}/{expected_plans}，{plan_time//60:02d}:00 {_rain_severity_text(grade)}")
                            continue
                        # The fixed feeder set must remain geometrically usable
                        # across this entire five-minute planning interval.
                        stable={(int(g),int(s)):float(e) for g,s,e in plan_gsls}
                        profiles={pair:[(plan_time,elevation,float(cached[pair[1],2])/1000.,float(cached[pair[1],0]),float(cached[pair[1],1]))]
                                  for pair,elevation in stable.items()} if planner.config.selection_strategy=="window_margin" else None
                        sample_times=[min(plan_time+offset,int(cfg.duration_s)-1) for offset in (60,120,180,240,299)]
                        for sample_time in sample_times:
                            if self._stop.is_set():return
                            sample_index=min(total_frames-1,max(0,round(sample_time/cfg.step_s)))
                            sample_cached=np.asarray(orbit_cache[sample_index]);sample_xyz=sample_cached[:,3:6]
                            sample_rows,_=compute_gsl_rows(sample_xyz,cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                            visible={(int(g),int(s)):float(e) for g,s,e in sample_rows}
                            stable={pair:min(elevation,visible[pair]) for pair,elevation in stable.items() if pair in visible}
                            if profiles is not None:
                                profiles={pair:profiles[pair]+[(sample_time,visible[pair],float(sample_cached[pair[1],2])/1000.,float(sample_cached[pair[1],0]),float(sample_cached[pair[1],1]))]
                                          for pair in stable}
                        plan_gsls=[[gateway,satellite,round(elevation,2)] for (gateway,satellite),elevation in stable.items()]
                        traffic_source=traffic_cache_blobs if traffic_cache_blobs is not None else traffic_cache_connection
                        _traffic,plan_traffic,_elapsed=read_traffic_cache_frame(traffic_source,frame_at)
                        # Route selection sees the entire fixed five-minute
                        # window.  Average per-source spatial demand across
                        # six samples, then scale to the peak sampled total.
                        # This avoids treating all six peaks as simultaneous.
                        traffic_sum={};priority_sum={};sample_totals=[]
                        for sample_index in [frame_at]+[min(total_frames-1,max(0,round(ti/cfg.step_s))) for ti in sample_times]:
                            if sample_index==frame_at:
                                source_rows=plan_traffic;grid_rows=_traffic
                            else:
                                grid_rows,source_rows,_sample_elapsed=read_traffic_cache_frame(traffic_source,sample_index)
                            for sid,amount in priority_traffic_by_satellite(grid_rows,cfg.priority_task_regions,include_hotspots=True).items():
                                priority_sum[sid]=priority_sum.get(sid,0.)+amount
                            sample_totals.append(sum(float(row[1]) for row in source_rows))
                            for row in source_rows:
                                sid=int(row[0]);traffic_sum[sid]=traffic_sum.get(sid,0.)+float(row[1])
                        average_total=sum(sample_totals)/len(sample_totals)
                        scale=max(sample_totals)/average_total if average_total>1e-12 else 1.
                        plan_traffic=[[sid,amount*scale/len(sample_totals)] for sid,amount in traffic_sum.items() if amount>1e-12]
                        plan_priority={sid:amount*scale/len(sample_totals) for sid,amount in priority_sum.items() if amount>1e-12}
                        for grade,scenario_percentile in grades:
                            if self._stop.is_set():return
                            plan_started=time.perf_counter()
                            window_rates=None
                            if profiles is not None:
                                window_rates={}
                                for (gateway,satellite),samples in profiles.items():
                                    station=cfg.stations[gateway];states=[]
                                    for sample_time,elevation,altitude_km,sat_lat,sat_lon in samples:
                                        fade=(forecast_rain_attenuation_db(station,elevation,sample_time) if cfg.rain_source in ("imerg_csv","weather_forecast") else synthetic_rain_attenuation_db(station,elevation,grade,sample_time,{"lat":sat_lat,"lon":sat_lon})) if planner.config.rain_enabled else 0.
                                        slant=_slant_distance_km(altitude_km,elevation)
                                        snr,mcs,rate=link_state(elevation,planner.config,fade,slant)
                                        states.append((rate,snr,mcs,fade,elevation,sample_time))
                                    rate,snr,mcs,fade,elevation,worst_time=min(states,key=lambda item:(item[0],item[1]))
                                    window_rates[(gateway,satellite)]={"rate_gbps":rate,"mean_rate_gbps":sum(item[0] for item in states)/len(states),"snr_db":snr,"modcod":mcs,
                                                                         "rain_attenuation_db":fade,"worst_elevation_deg":elevation,
                                                                         "worst_time_s":worst_time}
                            plan=planner.generate(plan_time,plan_positions,plan_links,plan_gsls,plan_traffic,rain_scenario_percentile=scenario_percentile,rain_grade=grade,commit=False,window_rates=window_rates,priority_traffic=plan_priority)
                            if self._stop.is_set():return
                            plan.update(id=f"offline_{grade}_{plan_time}",generation=len(catalog)+1,offline=True,epoch_index=epoch_index,
                                        valid_from_s=float(plan_time),valid_until_s=float(plan_time+planning_interval_s),calculation_ms=round((time.perf_counter()-plan_started)*1000,3),
                                        full_window_visibility_required=True,visibility_sample_times_s=[plan_time]+sample_times,
                                        stable_visible_candidate_count=len(plan_gsls),tle_asset="base_data/satellites.tles",tle_asset_hash=tle_asset_hash)
                            for link in plan.get("links",[]):
                                name,line1,line2=tle_records[int(link["satellite"])]
                                link["tle"]={"name":name,"line1":line1,"line2":line2}
                            catalog.append(plan)
                            self.progress.emit(round(100*len(catalog)/expected_plans),f"离线规划：已完成 {len(catalog)}/{expected_plans}，{plan_time//60:02d}:00 {_rain_severity_text(grade)}，本方案 {plan['calculation_ms']/1000:.1f}s")
                    self._offline_catalog=catalog;self._installed_offline_key=None
                    if self._stop.is_set():return
                    total_planning_ms=round((time.perf_counter()-planning_started)*1000,3)
                    statistics={"total_calculation_ms":total_planning_ms,"average_calculation_ms":round(sum(float(p.get("calculation_ms",0)) for p in catalog)/max(1,len(catalog)),3),"maximum_calculation_ms":max((p.get("calculation_ms",0) for p in catalog),default=0),"generated_at":datetime.now().astimezone().isoformat()}
                    for plan in catalog:plan["batch_total_calculation_ms"]=total_planning_ms;plan["planning_cache_reused"]=False;plan["planning_spec_hash"]=offline_spec_hash
                    if offline_cache_path:
                        offline_cache_path.parent.mkdir(parents=True,exist_ok=True);temporary_offline=offline_cache_path.with_suffix(".building.json")
                        temporary_offline.write_text(json.dumps({"spec":offline_spec,"planning_spec_hash":offline_spec_hash,"statistics":statistics,"plans":catalog},ensure_ascii=False,separators=(",",":")),encoding="utf-8");temporary_offline.replace(offline_cache_path)
                        record_offline_asset(False,statistics)
                    if self.result_store is not None:self.result_store.set_metadata("offline_plans",catalog)
                    self._write_plan_pointing_audit(catalog)
                    append_diagnostic(diagnostic_path,"offline_planning_completed",plan_count=len(catalog),total_ms=total_planning_ms,average_ms=round(total_planning_ms/max(1,len(catalog)),3),maximum_ms=max((p.get("calculation_ms",0) for p in catalog),default=0))
                    self.offline_planning_ready.emit(catalog);self.progress.emit(100,f"离线规划完成：{len(catalog)}个方案，用时 {total_planning_ms/1000:.1f}s")
                    continue
                if paused:
                    # Wait for the final map callback before re-enabling cyclic GC.
                    # The deadline also covers a hidden or unresponsive page.
                    if (self.completed_naturally and not self._final_frame_presented.is_set()
                            and time.perf_counter()<final_presentation_deadline):
                        next_due=time.perf_counter();self._stop.wait(0.03);continue
                    if gc_was_enabled and not gc.isenabled():gc.enable()
                    next_due=time.perf_counter();self._stop.wait(0.03);continue
                frame_index = next_frame
                if self._stop.is_set(): break
                # A frame creates tens of thousands of short-lived lists. The
                # cyclic collector occasionally scanned them in the middle of
                # NumPy/graph stages, producing 0.6-1.1 s random stalls. Refcount
                # cleanup remains active; defer cyclic collection until pause/end.
                if gc.isenabled():gc.disable()
                # Load the static ITU rain maps before starting the first-frame
                # processing clock. They are immutable and cached by rain_model.
                if frame_index==0 and cfg.rain_enabled:
                    from constellation_sim.algorithm.rain_model import _itu_grid
                    preload_started=time.perf_counter()
                    if any(station.get("rain_height_km") in (None,"") for station in cfg.stations):_itu_grid("h0")
                    if any(station.get("rain_rate_001_mmh") in (None,"") for station in cfg.stations):_itu_grid("r001")
                    append_diagnostic(diagnostic_path,"rain_maps_preloaded",duration_ms=round((time.perf_counter()-preload_started)*1000,3))
                wall_start = time.perf_counter(); sim_time = min(frame_index * cfg.step_s, cfg.duration_s)
                if planner is not None and self._offline_catalog:
                    epoch_start=min(300,int(sim_time//300)*300)
                    slot_start=int((sim_time-epoch_start)//60)*60 if planner.config.selection_strategy=="slot_tracking" else 0
                    key=(offline_grade,epoch_start,slot_start)
                    if key!=self._installed_offline_key:
                        selected=next((row for row in self._offline_catalog if row.get("rain_grade")==offline_grade and int(row.get("valid_from_s",0))==epoch_start),None)
                        if selected is not None:
                            if selected.get("slot_plans"):
                                selected=selected["slot_plans"][min(len(selected["slot_plans"])-1,slot_start//60)]
                            planner.install_offline_plan(selected);self._installed_offline_key=key
                stage_start=wall_start;timings={}
                observer.date = epoch + timedelta(seconds=sim_time)
                positions, xyz = [], []
                if orbit_cache is not None:
                    # Read the mapped frame as one contiguous block. Iterating a
                    # memmap row-by-row creates NumPy scalar objects and was the
                    # dominant cost for 20,000 satellites.
                    cached=np.asarray(orbit_cache[frame_index]);count=len(satellites)
                    position_array=np.empty((count,5),dtype=np.float64);position_array[:,0]=np.arange(count);position_array[:,1]=satellite_planes;position_array[:,2:4]=np.round(cached[:,0:2],6);position_array[:,4]=np.round(cached[:,2],1)
                    positions=position_array.tolist()
                    for row in positions:row[0]=int(row[0]);row[1]=int(row[1])
                    xyz=cached[:,3:6]
                elif analytic_walker:
                    try:
                        import numpy as np
                        params=np.asarray(analytic_params,dtype=float);radius=params[:,0];inc=params[:,1];raan=params[:,2];u=params[:,3]+params[:,4]*sim_time
                        cos_u=np.cos(u);sin_u=np.sin(u);cos_o=np.cos(raan);sin_o=np.sin(raan);cos_i=np.cos(inc);sin_i=np.sin(inc)
                        x=radius*(cos_o*cos_u-sin_o*sin_u*cos_i);y=radius*(sin_o*cos_u+cos_o*sin_u*cos_i);z=radius*sin_u*sin_i
                        earth_angle=greenwich_sidereal_angle(epoch)+7.2921150e-5*sim_time;ce=math.cos(earth_angle);se=math.sin(earth_angle);xe=ce*x+se*y;ye=-se*x+ce*y
                        latitudes=np.degrees(np.arctan2(z,np.sqrt(xe*xe+ye*ye)));longitudes=np.degrees(np.arctan2(ye,xe));altitudes=radius-EARTH_RADIUS_M
                        xyz=list(zip(xe.tolist(),ye.tolist(),z.tolist()))
                        positions=[[sid,satellite_planes[sid],round(float(latitudes[sid]),6),round(float(longitudes[sid]),6),round(float(altitudes[sid]),1)] for sid in range(len(satellites))]
                    except ImportError as exc:
                        raise RuntimeError("大规模Walker快速计算需要numpy") from exc
                else:
                    for sid, satellite in enumerate(satellites):
                        try:satellite.compute(observer)
                        except RuntimeError as exc:raise RuntimeError(f"卫星 {sid} 无法在 t={sim_time:g}s（{observer.date}）进行轨道外推。请检查TLE有效性，以及椭圆轨道的近地点是否进入地球或大气层。") from exc
                        lat=math.degrees(float(satellite.sublat));lon=math.degrees(float(satellite.sublong));alt=float(satellite.elevation)
                        positions.append([sid,satellite_planes[sid],round(lat,6),round(lon,6),round(alt,1)]);xyz.append(geodetic_to_ecef(lat,lon,alt))
                timings["orbit_ms"]=round((time.perf_counter()-stage_start)*1000,1);stage_start=time.perf_counter()
                frame_time=epoch+timedelta(seconds=sim_time)
                gsl_future=executor.submit(compute_gsl_rows,xyz,cfg.stations,cfg.min_elevation_deg,cfg.max_gsl_km)
                traffic_cache_source=traffic_cache_blobs if traffic_cache_blobs is not None else traffic_cache_connection
                if traffic_cache_blobs is not None:
                    # Decode in the simulation thread. Background zlib/marshal
                    # work intermittently held the GIL for more than one second,
                    # delaying frame delivery and making the timeline jump.
                    traffic_rows,satellite_traffic,timings["traffic_ms"]=read_traffic_cache_frame(traffic_cache_blobs,frame_index)
                    traffic_future=None
                else:
                    traffic_future=executor.submit(read_traffic_cache_frame,traffic_cache_source,frame_index) if traffic_cache_source is not None else executor.submit(compute_traffic_rows,traffic_model,traffic_cells,positions,cfg.min_elevation_deg,frame_time)
                links = []
                max_isl_m = cfg.max_isl_km * 1000
                if candidates:
                    edge_array=candidate_array;coordinates=np.asarray(xyz);a_idx=edge_array[:,0];b_idx=edge_array[:,1];kinds=edge_array[:,2];point_a=coordinates[a_idx];delta=coordinates[b_idx]-point_a;distance_sq=np.einsum("ij,ij->i",delta,delta)
                    valid=np.ones(len(edge_array),dtype=bool)
                    if max_isl_m>0:valid&=distance_sq<=max_isl_m*max_isl_m
                    latitude=np.asarray([row[2] for row in positions]);valid&=(kinds==0)|((np.abs(latitude[a_idx])<=cfg.latitude_limit_deg)&(np.abs(latitude[b_idx])<=cfg.latitude_limit_deg))
                    denominator=np.maximum(distance_sq,1.0);closest_t=np.clip(-np.einsum("ij,ij->i",point_a,delta)/denominator,0.0,1.0);closest=point_a+closest_t[:,None]*delta;valid&=np.einsum("ij,ij->i",closest,closest)>EARTH_RADIUS_M**2
                    links=edge_array[valid].tolist()
                timings["isl_ms"]=round((time.perf_counter()-stage_start)*1000,1);stage_start=time.perf_counter()
                seams = []
                seam_pairs = seam_candidates
                if cfg.walker_layout == "star" and seam_candidates and len(shell_runs)==1:
                    source_ids = sorted({a for a, _b, _kind in seam_candidates})
                    target_plane = (cfg.seam_after_plane + 1) % cfg.planes
                    target_ids = range(target_plane * per_plane, (target_plane + 1) * per_plane)
                    seam_pairs = []
                    for a in source_ids:
                        xa, ya, za = xyz[a]
                        b = min(target_ids, key=lambda sid: (xyz[sid][0]-xa)**2 +
                                (xyz[sid][1]-ya)**2 + (xyz[sid][2]-za)**2)
                        seam_pairs.append((a, b, 1))
                for a, b, _kind in seam_pairs:
                    if abs(positions[a][2]) > cfg.latitude_limit_deg or abs(positions[b][2]) > cfg.latitude_limit_deg:
                        continue
                    xa, ya, za = xyz[a]; xb, yb, zb = xyz[b]
                    distance = math.sqrt((xa-xb)**2 + (ya-yb)**2 + (za-zb)**2)
                    if max_isl_m > 0 and distance > max_isl_m: continue
                    if not line_clear_of_earth(xyz[a], xyz[b]): continue
                    seams.append([a, b])
                gsls,timings["gsl_ms"]=gsl_future.result()
                if traffic_future is not None:traffic_rows,satellite_traffic,timings["traffic_ms"]=traffic_future.result()
                stage_start=time.perf_counter()
                priority_regions=priority_traffic_by_region(traffic_rows,cfg.priority_task_regions,positions,satellite_traffic) if planner else {}
                priority_traffic=priority_traffic_by_satellite(traffic_rows,cfg.priority_task_regions,include_hotspots=True) if planner else {}
                traffic_by_satellite={int(row[0]):float(row[1]) for row in satellite_traffic}
                priority_traffic={sid:min(amount,traffic_by_satellite.get(sid,amount)) for sid,amount in priority_traffic.items()}
                timings["priority_ms"]=round((time.perf_counter()-stage_start)*1000,1)
                stage_start=time.perf_counter()
                planning = planner.update(sim_time, positions, links, gsls, satellite_traffic,
                    priority_traffic=priority_traffic,priority_traffic_regions=priority_regions) if planner else None
                timings["planner_update_ms"]=round((time.perf_counter()-stage_start)*1000,1)
                audit_started=time.perf_counter()
                if planning and planner.config.selection_strategy=="slot_tracking":
                    self._write_frame_pointing_audit(frame_index,sim_time,positions,planning,planner)
                timings["pointing_audit_ms"]=round((time.perf_counter()-audit_started)*1000,1)
                timings["dispatch_ms"]=round((time.perf_counter()-stage_start)*1000,1)
                # Keep the historical key for existing diagnostics consumers.
                timings["planning_ms"]=timings["dispatch_ms"]
                if planning:
                    active=planning.get("active_evaluation") or {}
                    active_plan=planning.get("execution_plan") or planning.get("active_plan") or {}
                    context=planning.get("decision_context") or {}
                    demand=float(context.get("traffic_demand_gbps",active_plan.get("total_demand_gbps",0)) or 0)
                    physical_capacity=float(active.get("actual_capacity_gbps",0) or 0)
                    deliverable_bound=float(active.get("theoretical_deliverable_gbps",min(demand,physical_capacity)) or 0)
                    route_allocated=sum(float(x.get("demand_gbps",0)) for x in active.get("routes",[]))
                    scheduled=float(active.get("scheduled_gbps",0) or 0)
                    delivered=float(planning.get("delivered_gbps",scheduled) or 0)
                    diagnostic={
                      "generation":planning.get("generation",0),"planning_event":bool(planning.get("planning_event")),
                      "dispatch_ms":timings["dispatch_ms"],
                      "planner_update_ms":timings["planner_update_ms"],
                      "pointing_audit_ms":timings["pointing_audit_ms"],
                      "initial_evaluation_ms":context.get("initial_evaluation_ms",0),
                      "initial_evaluation_detail_ms":context.get("initial_evaluation_detail_ms",{}),
                      "final_evaluation_ms":context.get("final_evaluation_ms",0),
                      "route_search_ms":context.get("route_search_ms",0),
                      "shared_search_ms":context.get("shared_search_ms",0),
                      "shared_search_source_count":context.get("shared_search_source_count",0),
                      "shared_search_fallback_count":context.get("shared_search_fallback_count",0),
                      "shared_search_complete":context.get("shared_search_complete",False),
                      "shared_search_expired":context.get("shared_search_expired",False),
                      "shared_search_pruned":context.get("shared_search_pruned",False),
                      "shared_search_processed_labels":context.get("shared_search_processed_labels",0),
                      "shared_search_pending_labels":context.get("shared_search_pending_labels",0),
                      "shared_search_feeder_count":context.get("shared_search_feeder_count",0),
                      "shared_search_max_labels":context.get("shared_search_max_labels",0),
                      "long_review_improved":context.get("long_review_improved",0),
                      "long_review_hop_reduction":context.get("long_review_hop_reduction",0),
                      "long_review_exact_source_count":context.get("long_review_exact_source_count",0),
                      "long_review_exact_expired":context.get("long_review_exact_expired",False),
                      "graph_build_ms":context.get("graph_build_ms",0),
                      "local_route_search_ms":context.get("local_route_search_ms",0),
                      "repair_source_count":context.get("repair_source_count",0),
                      "route_rebuild_ms":context.get("route_rebuild_ms",0),
                      "p95_review_threshold_hops":context.get("p95_review_threshold_hops"),
                      "p95_adjusted_route_count":context.get("p95_adjusted_route_count",0),
                      "p95_adjusted_gbps":context.get("p95_adjusted_gbps",0),
                      "p95_search_ms":context.get("p95_search_ms",0),
                      "scheduling_event":bool(planning.get("scheduling_event")),"action":planning.get("action",""),
                      "capacity_weight":context.get("capacity_weight"),"delay_weight":context.get("delay_weight"),
                      "delay_reference_ms":context.get("delay_reference_ms"),"demand_gbps":round(demand,6),
                      "planned_capacity_gbps":active.get("ideal_capacity_gbps",active_plan.get("total_capacity_gbps",0)),
                      "physical_capacity_gbps":round(physical_capacity,6),"route_allocated_gbps":round(route_allocated,6),
                      "scheduled_gbps":round(scheduled,6),"delivered_gbps":round(delivered,6),
                      "capacity_shortfall_gbps":round(max(0.,demand-deliverable_bound),6),
                      "routing_shortfall_gbps":round(max(0.,deliverable_bound-route_allocated),6),
                      "execution_shortfall_gbps":round(max(0.,route_allocated-scheduled),6),
                      "switching_loss_gbps":planning.get("switching_loss_gbps",0),
                      "traffic_satellite_count":context.get("traffic_satellite_count",0),
                      "routed_satellite_count":active.get("routed_source_count",active.get("route_count",0)),"route_count":active.get("route_count",0),"planned_link_count":context.get("planned_link_count",0),
                      "active_link_count":context.get("active_link_count",0),"route_available_ratio":context.get("route_available_ratio",0),
                      "business_route_satisfaction_ratio":context.get("business_route_satisfaction_ratio",0),
                      "route_capacity_gap_gbps":context.get("route_capacity_gap_gbps",0),
                      "capacity_achievement_ratio":context.get("capacity_achievement_ratio",0),
                      "unrouted_traffic_satellite_count":context.get("unrouted_traffic_satellite_count",0),
                      "unrouted_business_gbps":context.get("unrouted_business_gbps",0),
                      # Keep frame diagnostics compact. Full source lists and
                      # the 80-link selection signature were being written on
                      # every frame and added avoidable storage latency.
                      "unrouted_satellite_ids":list(context.get("unrouted_satellite_ids",[]))[:20],
                      "unrouted_reason":context.get("unrouted_reason","无"),
                      "weighted_delay_ms":active.get("business_propagation_delay_ms",0),
                      "p95_delay_ms":active.get("p95_propagation_delay_ms",0),
                      "constraint_source":context.get("constraint_source",""),
                      "objective":active_plan.get("objective_diagnostics",{}) if planning.get("planning_event") else {}}
                    hop_data=_hop_statistics(active.get("routes",[]))
                    diagnostic.update(actual_p95_hops=hop_data.get("p95_business_hops"),
                        actual_max_hops=hop_data.get("maximum_business_hops"),
                        actual_hop_route_counts=hop_data.get("hop_route_counts"),
                        actual_hop_traffic_share=hop_data.get("hop_traffic_share"),
                        priority_route_exchange_count=context.get("priority_route_exchange_count",0),
                        sampled_plan_start_s=context.get("sampled_plan_start_s"),
                        sampled_plan_routes=context.get("sampled_plan_routes",0),
                        sampled_plan_used_routes=context.get("sampled_plan_used_routes",0),
                        sampled_plan_used_gbps=context.get("sampled_plan_used_gbps",0),
                        phase_shortcut_count=context.get("phase_shortcut_count",0),
                        phase_shortcut_exchange_count=context.get("phase_shortcut_exchange_count",0),
                        realtime_route_search_coverage=context.get("realtime_route_search_coverage"))
                    append_diagnostic(diagnostic_path,"planning_diagnostic",frame=frame_index,sim_time_s=sim_time,**diagnostic)
                    # Keep one compact in-memory topology snapshot for the worst
                    # routing gap in each 60-second interval; analyze off-thread.
                    bucket=int(sim_time//60);gap=max(0.,demand-delivered)
                    if diagnostic_bucket is not None and bucket!=diagnostic_bucket:
                        if diagnostic_peak is not None:
                            if diagnostic_future is None or diagnostic_future.done():
                                diagnostic_future=executor.submit(_record_route_gap_diagnostic,diagnostic_path,diagnostic_peak)
                            else:
                                append_diagnostic(diagnostic_path,"route_gap_analysis_skipped",frame=diagnostic_peak["frame"],reason="previous_analysis_running")
                        diagnostic_peak=None
                    diagnostic_bucket=bucket
                    if gap>0.01 and (diagnostic_peak is None or gap>diagnostic_peak["gap"]):
                        diagnostic_peak={"frame":frame_index,"time":sim_time,"gap":gap,"node_count":len(positions),
                            "edges":[(int(row[0]),int(row[1])) for row in links],
                            "coordinates":[(float(row[2]),float(row[3])) for row in positions],
                            "stations":[(float(station["lat"]),float(station["lon"])) for station in cfg.stations],
                            "demands":{int(row[0]):max(0.,float(row[1])*planner.config.traffic_landing_ratio) for row in satellite_traffic},
                            "priority":{int(source):float(amount)*planner.config.traffic_landing_ratio for source,amount in priority_traffic.items()},
                            "feeders":[(int(row["satellite"]),max(0.,float(row.get("rate_gbps",0.)))) for row in active.get("active_links",[])],
                            "routes":[(int(row["source"]),int(row["feeder"]),float(row.get("demand_gbps",0.))) for row in active.get("routes",[])],
                            "exit_limit":int(planner.config.realtime_exit_limit_per_source)}
                compute_ms = (time.perf_counter() - wall_start) * 1000
                station_counts=[0]*len(cfg.stations);elevations=[]
                for gid,_sid,elevation in gsls:
                    if 0<=gid<len(station_counts):station_counts[gid]+=1
                    elevations.append(elevation)
                same_count=sum(1 for row in links if row[2]==0);cross_count=len(links)-same_count
                frame_summary={"index":frame_index,"time_s":sim_time,"absolute_time":frame_time.isoformat(),"compute_ms":round(compute_ms,1),"satellite_count":len(positions),"same_isl_count":same_count,"cross_isl_count":cross_count,"seam_disabled_count":len(seams),"gsl_count":len(gsls),"visible_satellite_count":len({row[1] for row in gsls}),"active_gateway_count":sum(x>0 for x in station_counts),"average_elevation_deg":round(sum(elevations)/len(elevations),4) if elevations else "","max_elevation_deg":round(max(elevations),4) if elevations else "","station_visible_counts":station_counts}
                frame_payload={"index": frame_index, "total": total_frames, "time_s": sim_time,
                    "absolute_time": (epoch + timedelta(seconds=sim_time)).isoformat(),
                    "satellites": positions, "isls": links, "seams": seams,
                    "gsls": gsls, "traffic": traffic_rows,
                    "satellite_traffic": satellite_traffic,
                    "priority_satellite_traffic": [[sid,amount] for sid,amount in priority_traffic.items() if amount>0],
                    "planning": planning,
                    "summary":frame_summary,
                    "timings_ms":timings,
                    "compute_ms": round(compute_ms, 1)}
                with self._control_lock:self._latest_full_frame=frame_payload
                with self._control_lock:
                    display_options=dict(self._display_options)
                    seek_target=self._seek_target
                display_filter_ms=0.
                if display_options.get("map_visible",True) and not (seek_target is not None and frame_index<seek_target):
                    display_started=time.perf_counter();display_frame=MainWindow._filter_frame(frame_payload,display_options);display_filter_ms=(time.perf_counter()-display_started)*1000
                    display_frame["_display_filtered"]=True;display_frame["_emitted_perf"]=time.perf_counter();display_frame["_render_filter_ms"]=round(display_filter_ms,1)
                else:
                    # Keep the simulation clock and summaries current without
                    # filtering or queuing a hidden 20,000-satellite map frame.
                    display_frame={"index":frame_index,"total":total_frames,"time_s":sim_time,
                                   "summary":frame_summary,"_display_hidden":True,"_emitted_perf":time.perf_counter()}
                self.display_frame_ready.emit(display_frame)
                # Result compression used to run in the writer thread.  Its Python work
                # intermittently held the GIL and delayed otherwise quick frames without
                # appearing in the displayed compute time.  Do it here as an explicit,
                # measurable frame stage; the writer only performs SQLite I/O.
                storage_started=time.perf_counter()
                result_blob=b"M"+zlib.compress(marshal.dumps(frame_payload),1) if self.result_store is not None else None
                storage_ms=(time.perf_counter()-storage_started)*1000
                timings["storage_ms"]=round(storage_ms,1)
                timings["display_filter_ms"]=round(display_filter_ms,1)
                frame_payload["process_ms"]=round(compute_ms+display_filter_ms+storage_ms,1)
                if result_blob is not None:frame_payload["_result_blob"]=result_blob
                if self.result_store is not None:self.result_store.write_frame(frame_payload)
                interval_ms=1000*cfg.step_s/max(0.01,self._speed)
                append_diagnostic(diagnostic_path,"frame_computed",frame=frame_index,sim_time_s=sim_time,interval_budget_ms=round(interval_ms,1),process_ms=frame_payload["process_ms"],timings_ms=timings,satellite_count=len(positions),same_isl_count=same_count,cross_isl_count=cross_count,gsl_count=len(gsls),traffic_cell_count=len(traffic_rows))
                if planning:
                    self.trend_frame_ready.emit({"time_s":sim_time,
                        "demand_gbps":demand,"delivered_gbps":delivered,
                        "capacity_gbps":physical_capacity,
                        "access_gbps":float(context.get("access_traffic_gbps",0)),
                        "landing_ratio":float(context.get("landing_ratio",0))})
                # Qt result tables do not need a 20,000-satellite full payload
                # every simulated second. Queuing this large dictionary on
                # every frame let the GUI fall progressively behind; queued
                # table updates retained full position arrays/result blobs and
                # competed for the GIL, which made even the measured orbit
                # stage rise from ~16 ms to >1 s. Refresh result pages every
                # five simulated seconds, and always on a planning event/final
                # frame. The independently filtered map stream remains live.
                result_view_due=(not (seek_target is not None and frame_index<seek_target) and
                                 (frame_index%max(1,int(round(5/max(cfg.step_s,1e-9))))==0 or
                                 frame_index==total_frames-1 or bool((planning or {}).get("planning_event"))))
                if result_view_due:
                    # Result widgets read planning and frame identity only. Do not
                    # marshal the 20k satellite/map arrays into the GUI queue.
                    result_view_frame={"index":frame_index,"total":total_frames,
                                       "time_s":sim_time,"absolute_time":frame_payload["absolute_time"],
                                       "planning":planning,"summary":frame_summary,
                                       "_result_only":True}
                    result_emit_started=time.perf_counter()
                    self.frame_ready.emit(result_view_frame)
                    append_diagnostic(diagnostic_path,"result_frame_emitted",frame=frame_index,
                        emit_ms=round((time.perf_counter()-result_emit_started)*1000,1))
                planning_context=(planning or {}).get("decision_context") or {}
                planning_detail=(f"（初评 {float(planning_context.get('initial_evaluation_ms',0)):.1f} / "
                                 f"路由修补 {float(planning_context.get('route_rebuild_ms',0)):.1f} / "
                                 f"重评 {float(planning_context.get('final_evaluation_ms',0)):.1f}）") if planner else ""
                self.progress.emit(round((frame_index + 1) * 100 / total_frames),
                    f"第 {frame_index + 1}/{total_frames} 帧，总处理 {frame_payload['process_ms']:.1f} ms｜模型 {compute_ms:.1f}｜地图过滤 {display_filter_ms:.1f}｜存储编码 {storage_ms:.1f}｜轨道 {timings['orbit_ms']:.1f}｜ISL {timings['isl_ms']:.1f}｜GSL {timings['gsl_ms']:.1f}｜业务 {timings['traffic_ms']:.1f}｜实时调度 {timings['dispatch_ms']:.1f} ms{planning_detail}")
                next_frame = frame_index + 1
                if next_frame >= total_frames:
                    self.completed_naturally=True
                    final_presentation_deadline=time.perf_counter()+10.0
                    next_frame=total_frames-1
                    with self._control_lock:self._paused=True
                    self.paused_changed.emit(True)
                    continue
                # Keep simulation time tied to one monotonic deadline.  Recomputing
                # and then undoing the deadline on every 30 ms wakeup introduced
                # small cadence errors that became visible on the timeline.
                with self._control_lock:
                    speed=max(0.01,self._speed)
                    seek_target=self._seek_target
                interval=cfg.step_s/speed
                if not first_frame_submitted:
                    # Frame 0 performs the initial global plan. Starting its
                    # deadline before that work consumed most of the first
                    # one-second interval and made frames 0/1 arrive together.
                    # Start the display cadence after frame 0 is submitted.
                    next_due=time.perf_counter()+interval
                    first_frame_submitted=True
                else:
                    next_due+=interval
                schedule_now=time.perf_counter()
                append_diagnostic(diagnostic_path,"frame_schedule",frame=frame_index,next_frame=next_frame,
                    interval_ms=round(interval*1000,1),worker_frame_wall_ms=round((schedule_now-wall_start)*1000,1),
                    deadline_lag_ms=round((schedule_now-next_due)*1000,1),paused=self._paused)
                while not self._stop.is_set():
                    with self._control_lock:
                        if self._paused or self._seek_target is not None: break
                    now=time.perf_counter();remaining=next_due-now
                    if remaining < -interval:
                        next_due=now;remaining=0
                    if remaining <= 0: break
                    self._stop.wait(min(0.03, remaining))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            # The last frame is already in Qt's queue. Waiting releases the
            # GIL, so map transfer can finish before audit/writer teardown.
            # A timeout also covers a closed or unresponsive WebEngine page.
            presentation_wait_started_at=time.perf_counter()
            if self.completed_naturally:
                self._final_frame_presented.wait(timeout=2.)
            presentation_wait_ms=(time.perf_counter()-presentation_wait_started_at)*1000
            cleanup_started_at=time.perf_counter()
            try:self._flush_frame_pointing_audit()
            except Exception as exc:self.failed.emit(f"天线指向审计保存失败：{type(exc).__name__}: {exc}")
            audit_cleanup_ms=(time.perf_counter()-cleanup_started_at)*1000
            if "gc_was_enabled" in locals() and gc_was_enabled and not gc.isenabled():
                gc.enable()
            # Refcounts release acyclic frame data. A full cyclic collection
            # here holds the GIL just as Qt receives the final map frame.
            # Leave cycle collection to the normal interpreter scheduler.
            if "diagnostic_peak" in locals() and diagnostic_peak is not None and "executor" in locals():
                if diagnostic_future is None or diagnostic_future.done():
                    diagnostic_future=executor.submit(_record_route_gap_diagnostic,diagnostic_path,diagnostic_peak)
                    try:diagnostic_future.result(timeout=10.)
                    except Exception:pass
                else:append_diagnostic(diagnostic_path,"route_gap_analysis_skipped",frame=diagnostic_peak["frame"],reason="previous_analysis_running")
            executor_cleanup_started_at=time.perf_counter()
            if "executor" in locals():executor.shutdown(wait=True,cancel_futures=True)
            executor_cleanup_ms=(time.perf_counter()-executor_cleanup_started_at)*1000
            if "traffic_cache_connection" in locals() and traffic_cache_connection is not None:traffic_cache_connection.close()
            # Drain the result writer off the GUI thread.  Closing it from a
            # button/close event can block the Windows message loop.
            if self.result_store is not None:
                try:self.result_store.close()
                except Exception as exc:self.failed.emit(f"结果保存失败：{type(exc).__name__}: {exc}")
            append_diagnostic(locals().get("diagnostic_path", ""),"simulation_worker_cleanup",
                presentation_wait_ms=round(presentation_wait_ms,1),
                presentation_completed=self._final_frame_presented.is_set(),
                audit_ms=round(audit_cleanup_ms,1),executor_ms=round(executor_cleanup_ms,1),
                total_ms=round((time.perf_counter()-cleanup_started_at)*1000,1))
            self.finished.emit()

    def stop(self): self._stop.set()
    def set_paused(self, paused):
        with self._control_lock: self._paused = paused
    def set_speed(self, speed):
        with self._control_lock: self._speed = speed
    def set_seek_target(self, index):
        with self._control_lock:self._seek_target=index


class MainWindow(QMainWindow):
    filtered_frame_ready = Signal(dict, int)

    def __init__(self, *, load_map=True):
        super().__init__(); self.setWindowTitle("星地馈电链路与星座仿真验证系统")
        area = self.screen().availableGeometry()
        self.resize(min(1500,max(1,area.width()-32)), min(900,max(1,area.height()-80)))
        icon_path=Path(__file__).with_name("assets")/"satellite.svg"
        if icon_path.exists(): self.setWindowIcon(QIcon(str(icon_path)))
        self.thread = self.worker = None; self.web_ready = False; self.pending_frame = None; self.live_render_queue = deque(maxlen=1); self.transfer_queue = [];self.transfer_in_flight=False;self._thread_cleanup_pending=False;self.transfer_frame_index=-1
        self.last_transfer_page = None; self.last_sent_isls = {}

        self._frame_progress_queue=[];self._frame_progress_last_at=0.0;self._frame_progress_timer_pending=False
        self.latest_full_frame = None; self.current_full_frame = None; self.scenario_planes = None
        self.frame_cache = OrderedDict(); self.frame_cache_limit = 120; self.follow_live = True; self.is_paused = False
        self.summary_history = {}; self.active_config = None; self.prepared_metadata = None
        self.result_store=None; self.result_store_path=None; self.requested_result_path=None; self.loaded_result=False; self.loaded_frame_indices=[]; self.result_frame_position=0; self.result_playing=False;self.replay_render_pending_index=None;self.seek_wait_index=None
        self.user_stopping = False; self.prepared_ready = False; self.regenerate_pending=False;self._one_click_running=False;self._run_all_after_stop=False;self._closing=False;self._close_store_thread=None
        self.map_view_bounds=None;self.input_view_mode="topology";self.last_display_at=0.0;self.timeline_dragging=False;self.seeking_index=None;self.timeline_resume_after_drag=False;self._discard_transfer_on_callback=False
        self.render_filter_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="render-filter");self.render_filter_future=None;self.render_filter_generation=0
        self.filtered_frame_ready.connect(self._filtered_frame_ready)
        self.run_started_at=None;self.run_elapsed_s=0.0;self.preparation_started_at=None;self.offline_planning_started_at=None;self.elapsed_phase="idle";self._simulation_clock_pending=False; self._auto_left_collapsed=False; self._auto_right_collapsed=False; self._panel_animations=[]; self._last_cpu_time=time.process_time(); self._last_cpu_wall=time.perf_counter()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,True)
        self._build_ui(); self._apply_dashboard_style()
        self._enable_dark_title_bar()
        self.web.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        self.web.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        self.notice_banner=QLabel(self);self.notice_banner.setObjectName("noticeBanner");self.notice_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.notice_banner.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents,True);self.notice_banner.hide()
        self.web_channel=QWebChannel(self.web.page()); self.map_bridge=MapBridge(self); self.map_bridge.plane_filter_changed.connect(self._map_plane_filter_changed);self.map_bridge.viewport_changed.connect(self._map_viewport_changed);self.map_bridge.traffic_details_requested.connect(self._traffic_details_requested);self.map_bridge.satellite_path_requested.connect(self._satellite_path_requested);self.map_bridge.satellite_exit_comparison_requested.connect(self._satellite_exit_comparison_requested);self.map_bridge.input_view_changed.connect(self._input_view_changed); self.web_channel.registerObject("mapBridge",self.map_bridge); self.web.page().setWebChannel(self.web_channel)
        self.web.loadFinished.connect(self._web_loaded)
        if load_map:self.load_map()
        self.resource_timer=QTimer(self); self.resource_timer.timeout.connect(self._update_runtime_status); self.resource_timer.start(1000)
        self.result_play_timer=QTimer(self); self.result_play_timer.timeout.connect(self._advance_result_playback)

    def load_map(self):
        self.web.setUrl(QUrl.fromLocalFile(str(WEB_FILE)))

    def _enable_dark_title_bar(self):
        if sys.platform != "win32":return
        try:
            import ctypes
            enabled=ctypes.c_int(1)
            hwnd=int(self.winId()); dwm=ctypes.windll.dwmapi
            result=dwm.DwmSetWindowAttribute(hwnd,20,ctypes.byref(enabled),ctypes.sizeof(enabled))
            if result != 0:dwm.DwmSetWindowAttribute(hwnd,19,ctypes.byref(enabled),ctypes.sizeof(enabled))
            # Windows 11/新版 Windows 10：显式指定标题栏、标题文字和边框颜色。
            for attribute,color in ((35,0x001F1307),(36,0x00F7ECD9),(34,0x00664D1A)):
                value=ctypes.c_uint(color); dwm.DwmSetWindowAttribute(hwnd,attribute,ctypes.byref(value),ctypes.sizeof(value))
        except Exception:
            pass

    def showEvent(self,event):
        self._enable_dark_title_bar()
        super().showEvent(event)
        QTimer.singleShot(0,self._enforce_splitter_layout)

    def set_fullscreen(self, enabled):
        if enabled:
            self.showFullScreen()
        else:
            self.showMaximized()

    def exit_fullscreen(self):
        if self.isFullScreen():
            self.set_fullscreen(False)

    def changeEvent(self,event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self,"fullscreen_action"):
            self.fullscreen_action.setChecked(self.isFullScreen())
            self.exit_fullscreen_action.setEnabled(self.isFullScreen())

    def _apply_dashboard_style(self):
        self.setStyleSheet("""
            QMainWindow,QWidget{background:#07131f;color:#d9ecf7;font-family:'Microsoft YaHei';font-size:14px}
            QMenuBar,QMenu,QToolBar,QStatusBar{background:#0a1b2a;color:#d9ecf7;border-color:#18384d}
            QToolBar{spacing:5px;padding:4px;border:0}
            QToolButton{background:transparent;color:#cce8f5;border:1px solid transparent;border-radius:3px;padding:5px}
            QToolButton:hover{background:#123d54;border-color:#1d6f8d} QToolButton:pressed{background:#0c2c3d}
            QWidget#projectRail{background:#081b29;border-right:1px solid #1a526d}
            QWidget#propertyRail{background:#081b29;border-left:1px solid #1a526d}
            QToolButton#verticalProjectTab,QToolButton#verticalPropertyTab{background:#0b2636;color:#58d9ed;border:0;border-bottom:1px solid #163d50;border-radius:0;padding:8px 10px;font-size:14px;font-weight:700;text-align:left}
            QToolButton#verticalProjectTab:hover,QToolButton#verticalPropertyTab:hover{background:#10384b;color:#ffffff}
            QToolButton#verticalProjectTab:checked{background:#0e3b4e;color:#7eecf8;border-left:4px solid #2ddff5}
            QWidget#secondaryProjectNav{background:#071923;border:0;border-left:1px solid #205066;border-radius:0}
            QToolButton#secondaryProjectTab{background:transparent;color:#91a9b8;border:0;border-radius:3px;padding:7px 8px 7px 14px;text-align:left;font-size:13px;font-weight:400}
            QToolButton#secondaryProjectTab:hover{background:#0c3041;color:#dff8ff}
            QToolButton#secondaryProjectTab:checked{background:#0d5268;color:#ffffff;border-left:3px solid #42e8ff;font-weight:600}
            QToolButton#verticalPropertyTab:checked{background:#105b73;color:#ffffff;border-left:3px solid #42e8ff}
            QTabWidget::pane{border:1px solid #1d4a63;background:#081724}
            QTabBar::tab{background:#0d2638;color:#91afc2;padding:7px 14px;border:1px solid #193f55}
            QTabBar::tab:selected{color:#62e8ff;background:#11354a;border-bottom:2px solid #25d9ff}
            QWidget#topologyCommandBar{background:#07131f;border:0}
            QWidget#diagnosticControlGroup{background:#0a2434;border:1px solid #143b4e;border-radius:5px}
            QLabel#diagnosticControlLabel{color:#648a9c;padding:0 6px 0 0;font-size:11px}
            QPushButton#mapModeButton{min-width:64px;min-height:27px;padding:0 10px;margin:0;background:transparent;color:#8fb2c2;border:0;border-radius:4px}
            QPushButton#mapModeButton:hover{background:#103c50;color:#dffaff;border-color:#28aeca}
            QPushButton#mapModeButton:checked{background:#0d6078;color:#ffffff;border:1px solid #50e6ff;font-weight:600}
            QWidget#centeredTabNavigation{background:#081824;border:0}
            QStackedWidget#workspaceContextNav,QWidget#contextNavPage{background:transparent;border:0}
            QWidget#segmentedTabGroup,QWidget#planningSegmentGroup{background:#0a2434;border:1px solid #143b4e;border-radius:6px}
            QWidget#mainSegmentGroup{background:transparent;border:0}
            QWidget#mainSegmentGroup QPushButton#segmentedTabButton{min-width:100px;min-height:30px;margin:0;padding:0 12px;background:transparent;color:#789eaf;border:0;border-bottom:2px solid transparent;border-radius:0}
            QWidget#planningSegmentGroup QPushButton#segmentedTabButton{min-width:82px;min-height:29px;margin:0;padding:0 9px;background:#0a2434;color:#8baebe;border:0;border-radius:5px}
            QPushButton#segmentedTabButton:hover{background:#103c50;color:#dffaff;border-color:#28aeca}
            QWidget#mainSegmentGroup QPushButton#segmentedTabButton:checked{background:#0d2d3e;color:#62e8ff;border:0;border-bottom:2px solid #2de2ff;font-weight:600}
            QWidget#planningSegmentGroup QPushButton#segmentedTabButton:checked{background:#0d6078;color:#ffffff;border:1px solid #42dff8;font-weight:600}
            QWebEngineView{border:0;background:#07131f}
            QTreeWidget,QTableWidget,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{background:#091b29;color:#d9ecf7;border:1px solid #1c4961;selection-background-color:#12617b}
            QLineEdit:disabled,QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled,QTableWidget:disabled{background:#0a131b;color:#4f6876;border-color:#20333e}
            QCheckBox{spacing:8px;color:#d9ecf7;padding:3px} QCheckBox:disabled{color:#9ab2bd}
            QCheckBox::indicator{width:17px;height:17px;border:2px solid #39cce8;border-radius:3px;background:#07131f}
            QCheckBox::indicator:hover{border-color:#ffffff;background:#0d3042}
            QCheckBox::indicator:unchecked:disabled{background:#0b151d;border:2px solid #526b78}
            QCheckBox::indicator:checked{background:#00d8f5;border:3px solid #d9fbff}
            QCheckBox::indicator:checked:disabled{background:#00bcd8;border:3px solid #c8f8ff}
            QPushButton{background:#0d4058;color:#dff8ff;border:1px solid #1aa9d0;border-radius:3px;padding:5px 10px}
            QPushButton:hover{background:#12617b;border-color:#5ce8ff} QPushButton:disabled{color:#506876;border-color:#29404e;background:#10202a}
            QProgressBar{background:#08141e;border:1px solid #1a455c;border-radius:3px;text-align:center;color:#d9ecf7}
            QProgressBar::chunk{background:#11bddd}
            QSplitter::handle{background:transparent;width:0px}
            QLabel#propertyTitle{font-size:14px;font-weight:600;color:#5cecff;background:#0b2638;border-left:3px solid #21d9ff;padding:8px}
            QLabel#statusSegment{background:#0b2638;border:1px solid #1a4d66;border-radius:3px;padding:3px 8px;color:#a9d7e8}
            QLabel#planningKpi{background:#0a2839;border-left:3px solid #27dfff;border-radius:3px;padding:8px 10px;color:#d8f5ff}
            QLabel#noticeBanner{background:#102a3a;color:#d9edf6;border:1px solid #28617a;border-left:4px solid #45b8d3;border-radius:5px;padding:10px 18px;font-size:12px;font-weight:600}
            QMenuBar::item:selected,QMenu::item:selected{background:#12526c;color:#ffffff}
        """)

    def _spin(self, minimum, maximum, value, decimals=None, suffix=""):
        from link_sim.ui.numeric_inputs import hide_step_buttons
        box = QDoubleSpinBox() if decimals is not None else QSpinBox()
        hide_step_buttons(box)
        box.setRange(minimum, maximum); box.setValue(value)
        if decimals is not None: box.setDecimals(decimals)
        box.setSuffix(suffix); return box

    def _action(self,text,standard_icon,callback):
        action=QAction(self.style().standardIcon(standard_icon),text,self); action.triggered.connect(callback); return action

    def _notify_pending(self,name):
        QMessageBox.information(self,name,f"{name}功能已预留，相关数据模型接入后启用。")

    def _show_notice(self,text,duration_ms=6500):
        self.notice_banner.setText(text);self.notice_banner.adjustSize()
        width=min(max(520,self.notice_banner.width()),max(520,self.width()-80));self.notice_banner.resize(width,self.notice_banner.height())
        bottom=max(8,self.height()-self.statusBar().height()-self.notice_banner.height()-12)
        self.notice_banner.move(max(20,(self.width()-width)//2),bottom);self.notice_banner.raise_();self.notice_banner.show()
        QTimer.singleShot(duration_ms,self.notice_banner.hide)

    def _export_scene_config(self):
        try: data=asdict(self._config())
        except Exception as exc: QMessageBox.warning(self,"场景参数错误",str(exc)); return
        if data["source"] == "walker":
            layout_name="WalkerStar" if data["walker_layout"]=="star" else "WalkerDelta"
            source_name=f"多壳层-{layout_name}" if data.get("walker_mode") in ("multi_shell","document_4_shell") else layout_name
        else:
            source_name=f'TLE-{Path(data["tle_path"]).stem or "未命名"}'
        isl_name="3ISL砖墙" if data["isl_pattern"]=="3isl_brick" else "4ISL网格"
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        filename=(f'场景_{source_name}_{data["satellite_count"]}星_{data["planes"]}轨_'
                  f'{data["altitude_km"]:g}km_倾角{data["inclination_deg"]:g}度_{isl_name}_'
                  f'纬度门限{data["latitude_limit_deg"]:g}度_时长{data["duration_s"]:g}s_'
                  f'步进{data["step_s"]:g}s_{len(data["stations"])}站_{stamp}.json')
        for char in '<>:"/\\|?*':filename=filename.replace(char,"-")
        path,_=QFileDialog.getSaveFileName(self,"导出场景",str(ROOT/filename),"JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8"); self.status.setText(f"场景已导出：{path}")
        self._refresh_cesium_view()

    def _import_scene_config(self):
        if self.worker is not None:
            QMessageBox.information(self,"仿真正在运行","请先结束当前仿真，再导入场景。"); return
        path,_=QFileDialog.getOpenFileName(self,"导入场景",str(ROOT),"场景文件 (*.json);;所有文件 (*)")
        if not path:self._refresh_cesium_view(); return
        try:
            data=json.loads(Path(path).read_text(encoding="utf-8"))
            self.source.setCurrentIndex(0 if data.get("source","walker")=="walker" else 1)
            self.tle_path.setText(str(data.get("tle_path","")))
            walker_mode=str(data.get("walker_mode","single"));self.walker_mode.setCurrentIndex(0 if walker_mode in ("multi_shell","document_4_shell") else 1)
            imported_shells=data.get("walker_shells",[]);self.shell_count.setValue(max(1,len(imported_shells))) if imported_shells else None
            for row,shell in enumerate(imported_shells):
                for col,key in enumerate(("name","altitude_km","inclination_deg","planes","per_plane")):
                    self.shell_table.item(row,col).setText(str(shell.get(key,self.shell_table.item(row,col).text())))
            self.sat_count.setValue(int(data.get("satellite_count",self.sat_count.value())))
            self.planes.setValue(int(data.get("planes",self.planes.value())))
            self.walker_layout.setCurrentIndex(1 if data.get("walker_layout")=="star" else 0)
            self.altitude.setValue(float(data.get("altitude_km",self.altitude.value())))
            self.inclination.setValue(float(data.get("inclination_deg",self.inclination.value())))
            eccentricity=float(data.get("eccentricity",0.0000001)); self.orbit_shape.setCurrentIndex(0 if eccentricity<=0.0000001 else 1); self.eccentricity.setValue(eccentricity)
            self.arg_perigee.setValue(float(data.get("arg_perigee_deg",self.arg_perigee.value())))
            self.satellite_antennas.setValue(int(data.get("satellite_antenna_count",4)));self.satellite_channels.setValue(int(data.get("satellite_channel_count",4)));self.satellite_channel_capacity.setValue(float(data.get("satellite_channel_capacity_gbps",10)));self.geo_interference.setChecked(bool(data.get("geo_interference_enabled",True)))
            self.geo_satellite_count.setValue(int(data.get("geo_satellite_count",3)));self.geo_center_longitude.setValue(float(data.get("geo_center_longitude_deg",110)));self.geo_longitude_spacing.setValue(float(data.get("geo_longitude_spacing_deg",30)));self.geo_altitude.setValue(float(data.get("geo_altitude_km",35786)));self.gso_i_over_n.setValue(float(data.get("gso_i_over_n_db",-12)));self.gso_protection_angle.setValue(float(data.get("gso_protection_angle_deg",10)))
            self.duration.setValue(float(data.get("duration_s",self.duration.value()))); self.step.setValue(float(data.get("step_s",self.step.value())))
            start_utc=data.get("simulation_start_utc") or self._simulation_start_utc()
            start_beijing=datetime.fromisoformat(start_utc).astimezone(timezone(timedelta(hours=8)))
            self.simulation_start.setDateTime(QDateTime.fromString(start_beijing.strftime("%Y-%m-%d %H:%M"),"yyyy-MM-dd HH:mm"))
            speed=f'{float(data.get("speed",1)):g}×'; self.speed.setCurrentText(speed)
            self._lat_limit_auto="latitude_limit_deg" not in data; self._setting_lat_limit=True; self.lat_limit.setValue(float(data.get("latitude_limit_deg",self.lat_limit.value()))); self._setting_lat_limit=False; self._sync_default_latitude_limit(); self.elevation.setValue(float(data.get("min_elevation_deg",self.elevation.value())))
            # 旧场景中的 max_gsl_km 已废弃，不再参与星地可见性计算。
            self.max_isl.setValue(float(data.get("max_isl_km",self.max_isl.value())) or 2000.0)
            self.gateway_eirp.setValue(float(data.get("gateway_eirp_dbw",65)));self.gateway_gt.setValue(float(data.get("gateway_gt_dbk",30)));self.gateway_array_loss.setValue(float(data.get("gateway_array_loss_db",1)))
            self.satellite_eirp.setValue(float(data.get("satellite_eirp_dbw",26)))
            self.feeder_frequency.setValue(float(data.get("feeder_frequency_ghz",39)))
            self.feeder_rolloff.setValue(float(data.get("feeder_rolloff",.20)))
            self.gateway_planning_enabled.setChecked(False)
            self.gateway_planning_mode.setCurrentIndex(1)
            self.gateway_max_sites.setValue(int(data.get("gateway_max_sites",12)));self.gateway_redundancy.setValue(int(data.get("gateway_redundancy",2)));self.gateway_max_antennas.setValue(int(data.get("gateway_max_antennas",20)))
            self.traffic_enabled.setChecked(bool(data.get("traffic_enabled",True)))
            self.traffic_grid_path.setText(str(data.get("traffic_grid_path", DEFAULT_TRAFFIC_GRID)))
            self.traffic_dense_percentile.setValue(float(data.get("traffic_dense_percentile",95)))
            self.traffic_dense_max_satellites.setValue(max(4,int(data.get("traffic_dense_max_satellites",4))))
            self.traffic_random_sigma.setValue(float(data.get("traffic_random_sigma",0)))
            self.traffic_outside_china_percent.setValue(float(data.get("traffic_outside_china_percent",15)))
            self.traffic_total_gbps.setValue(float(data.get("traffic_total_gbps",500)));self.traffic_landing_percent.setValue(float(data.get("traffic_landing_percent",30)))
            self.traffic_cluster_radius.setValue(float(data.get("traffic_cluster_radius_km",180)))
            self.priority_region_table.setRowCount(0)
            imported_regions=data.get("priority_task_regions")
            if imported_regions is None:
                imported_regions=[{"name":"中印边境重点区域","lat":23.7,"lon":92.5,"radius_km":350},
                                  {"name":"台湾重点区域","lat":23.7,"lon":121.0,"radius_km":350}]
            for region in imported_regions[:2]:
                lat,lon=region.get("lat",0),region.get("lon",0)
                if region.get("name")=="中印边境重点区域" and (round(float(lat),1),round(float(lon),1)) in ((33.0,79.0),(28.5,97.5),(25.5,91.5)):
                    lat,lon=23.7,92.5
                self._append_priority_region(region.get("name","重点区域"),lat,lon,region.get("radius_km",100))
            self.add_priority_region_btn.setEnabled(self.priority_region_table.rowCount()<2)
            self.rain_enabled.setChecked(True)
            rain_source=str(data.get("rain_source","geographic_auto"));self.rain_source.setCurrentIndex(1 if rain_source=="weather_forecast" else 0)
            self.rain_forecast_view.forecast_snapshot=data.get("weather_forecast") or None
            rain_sigmas=(0.50,0.35,0.20,0.12);rain_sigma=float(data.get("rain_sense_sigma",0.20));self.rain_sense.setCurrentIndex(min(range(len(rain_sigmas)),key=lambda i:abs(rain_sigmas[i]-rain_sigma)))
            self.rain_forecast.setValue(float(data.get("rain_forecast_hours",2)));self.rain_p90.setChecked(bool(data.get("rain_use_p90",True)))
            self.planning_enabled.setChecked(True)
            self.planning_period.setValue(float(data.get("planning_period_s",300)))
            self.planning_horizon.setValue(float(data.get("planning_horizon_s",1200)))
            self.planning_slot.setValue(float(data.get("planning_slot_s",15)))
            self.planning_capacity_reserve.setValue(float(data.get("planning_capacity_reserve_percent",20)))
            strategy_index=self.planning_strategy.findData(str(data.get("planning_selection_strategy","legacy")))
            self.planning_strategy.setCurrentIndex(max(0,strategy_index))
            feeder_mode_index=self.feeder_link_mode.findData(str(data.get("feeder_link_mode","single")))
            self.feeder_link_mode.setCurrentIndex(max(0,feeder_mode_index))
            self.planning_capacity_weight.setValue(100*float(data.get("planning_capacity_weight",.5)))
            self.fast_evaluation_period.setValue(float(data.get("fast_evaluation_period_s",1)))
            self.fast_adjust_period.setValue(1.0)
            self.route_update_period.setValue(float(data.get("route_update_period_s",15)))
            
            self.feeder_bandwidth.setValue(float(data.get("feeder_bandwidth_mhz",500)))
            self.snr_margin.setValue(float(data.get("snr_margin_db",1)))
            
            # 切换过程不再用人为百分比扣减业务量；链路中断和重路由结果
            # 已由实际可用容量与路径状态直接反映。
            self.switching_loss.setValue(0)
            self.modcod_table_path.setText(str(data.get("modcod_table_path","")))
            self.isl_pattern.setCurrentIndex(1 if data.get("isl_pattern")=="3isl_brick" else 0)
            layer_values=((self.show_sat,"show_satellites"),(self.show_same,"show_same_isl"),(self.show_cross,"show_cross_isl"),(self.show_gsl,"show_gsl"),(self.show_motion,"show_motion"),(self.show_labels,"show_labels"))
            for widget,key in layer_values:widget.setChecked(bool(data.get(key,True)))
            stations=data.get("stations",[])
            self.station_table.blockSignals(True); self.station_table.setRowCount(0)
            for station in stations:self._append_station(str(station.get("name","地面站")),float(station.get("lat",0)),float(station.get("lon",0)),float(station.get("alt",0)),int(station.get("antenna_count",20)),int(station.get("channel_count",station.get("antenna_count",20))))
            self.station_table.blockSignals(False); self._ensure_standby_planning(); self._refresh_scene_preview(); self.current_scene_node.setText(0,f"当前场景（{Path(path).stem}）"); self._show_property_section(0)
            self.status.setText(f"场景已导入：{path}")
        except Exception as exc:
            self.station_table.blockSignals(False); QMessageBox.critical(self,"导入场景失败",f"{type(exc).__name__}: {exc}")
        self._refresh_cesium_view()

    def _refresh_cesium_view(self):
        if hasattr(self,"web") and self.web_ready:
            self.web.page().runJavaScript("if(window.viewer){viewer.forceResize();viewer.scene.requestRender();}")

    @staticmethod
    def _result_scene_folder_name(cfg):
        source=("WalkerStar" if cfg.walker_layout=="star" else "WalkerDelta") if cfg.source=="walker" else f"TLE-{Path(cfg.tle_path).stem or '场景'}"
        name=f'场景_{source}_{cfg.satellite_count}星_{cfg.planes}轨_{cfg.duration_s:g}s_{cfg.step_s:g}s_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        for char in '<>:"/\\|?*':name=name.replace(char,"-")
        return name

    @staticmethod
    def _public_scenario(cfg):
        config=asdict(cfg);config.pop("result_directory",None);config.pop("scenario_directory",None);config.pop("speed",None)
        encoded=json.dumps(config,sort_keys=True,ensure_ascii=False,separators=(",",":"));scenario_hash=hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        source=("WalkerStar" if cfg.walker_layout=="star" else "WalkerDelta") if cfg.source=="walker" else f"TLE-{Path(cfg.tle_path).stem or '场景'}"
        shell_label=f"{len(cfg.walker_shells)}壳层" if cfg.source=="walker" and cfg.walker_shells else f"{cfg.altitude_km:g}km_{cfg.inclination_deg:g}度"
        isl_label="4ISL" if cfg.isl_pattern=="4isl_grid" else "3ISL"
        traffic_label="中国业务" if cfg.traffic_enabled and cfg.traffic_outside_china_percent<=0 else ("中国及周边业务" if cfg.traffic_enabled else "无业务")
        gateway_label="信关站自动规划" if cfg.gateway_planning_mode=="automatic" else f"{len(cfg.stations)}站"
        label=f"{source}_{shell_label}_{cfg.satellite_count}星_{cfg.planes}轨_{isl_label}_仰角{cfg.min_elevation_deg:g}度_{gateway_label}_{traffic_label}_时长{cfg.duration_s:g}s_步长{cfg.step_s:g}s"
        for char in '<>:"/\\|?*':label=label.replace(char,"-")
        scenario_id=f"SCN-{scenario_hash[:12].upper()}";scenario_dir=ROOT/"simulation_scenarios"/f"{label}_{scenario_id}";scenario_dir.mkdir(parents=True,exist_ok=True)
        public_config={"scenario_id":scenario_id,"config_hash":scenario_hash,"name":label,"config":config}
        (scenario_dir/"scenario_config.json").write_text(json.dumps(public_config,ensure_ascii=False,indent=2),encoding="utf-8")
        return scenario_id,scenario_hash,scenario_dir

    def _open_result_package(self):
        if self.worker is not None:QMessageBox.information(self,"仿真正在运行","请先结束当前仿真再打开结果包。"); return
        self.result_play_timer.stop(); self.result_playing=False
        path=QFileDialog.getExistingDirectory(self,"选择仿真场景结果目录",str(ROOT/"simulation_results"))
        if not path:return
        try:
            if self.result_store:self.result_store.close()
            store=ResultStore(path); config_data=store.get_metadata("config"); prepared=store.get_metadata("prepared")
            if not config_data or not prepared:raise ValueError("结果包缺少场景元数据")
            self.result_store=store; self.result_store_path=Path(path); self.loaded_result=True; self.follow_live=True; self.frame_cache.clear(); self.active_config=SimulationConfig(**config_data); self.scenario_planes=prepared["planes"]
            self.prepared_metadata=dict(prepared)
            self.planning_results.set_gateway_deployment(prepared.get("gateway_deployment",{}))
            self.loaded_frame_indices=store.frame_indices()
            if not self.loaded_frame_indices:raise ValueError("结果包中尚无已保存的动态帧")
            self.display_planes.setCurrentIndex(2); self.center_plane.setValue(1)
            self.timeline.setRange(self.loaded_frame_indices[0],self.loaded_frame_indices[-1]); self.timeline.setEnabled(True); self.prepared_ready=True; self.is_paused=True
            prepared["layers"]=self._layer_options(); prepared["center_plane"]=0; prepared["display_plane_count"]=0; prepared["priority_regions"]=list(self.active_config.priority_task_regions); self.web.page().runJavaScript(f"configureScenario({json.dumps(prepared,ensure_ascii=False)})")
            self.result_frame_position=0; self.result_playing=False; self.result_play_timer.stop()
            self.prepare_btn.setEnabled(False);self.start_btn.setText("播放结果"); self.start_btn.setEnabled(True); self.stop_btn.setEnabled(True); self.state_badge.setText("● 正在读取"); self.status.setText(f"正在读取结果包首帧：{path}")
            self._sync_run_controls()
            QTimer.singleShot(0,lambda:self._load_result_frame(self.loaded_frame_indices[0]))
        except Exception as exc:
            QMessageBox.critical(self,"打开结果包失败",f"{type(exc).__name__}: {exc}")

    def _load_result_frame(self,index):
        if not self.loaded_result or not self.result_store:return False
        if self.worker is not None:
            actual=index;frame=self.result_store.read_frame(index)
            if frame is None:
                latest=self.worker.latest_full_frame()
                if latest is not None and int(latest.get("index",-1))==index:frame=latest
        else:actual,frame=self.result_store.nearest_frame(index)
        if frame is None:self.status.setText("正在等待目标帧写入结果记录"); return False
        self.replay_render_pending_index=actual
        if self.worker is not None:self._show_full_frame(frame)
        else:self._queue_frame(frame)
        if hasattr(self,"planning_tabs") and self.planning_tabs.currentIndex() in (1,2,3):
            self.replay_render_pending_index=None
            self.timeline.setValue(actual)
        try:self.result_frame_position=self.loaded_frame_indices.index(actual)
        except ValueError:self.result_frame_position=0
        self.state_badge.setText("● 回放中" if self.result_playing else "● 已暂停")
        suffix="" if actual==index else f"（请求帧{index}未保存，已定位到最近的第{actual}帧）"
        self.status.setText(f"已读取 t={frame['time_s']:g} s {suffix}")
        return True

    def _result_interval_ms(self):
        step=self.active_config.step_s if self.active_config else 1.0; speed=float(self.speed.currentText().replace("×","")); return max(30,round(step*1000/speed))

    def _toggle_result_playback(self):
        if not self.loaded_frame_indices:return
        self.result_playing=not self.result_playing
        if self.result_playing:
            self.result_play_timer.start(self._result_interval_ms()); self.start_btn.setText("暂停结果"); self.state_badge.setText("● 回放中"); self.status.setText("正在回放已保存的仿真结果")
        else:
            self.result_play_timer.stop(); self.start_btn.setText("播放结果"); self.state_badge.setText("● 已暂停"); self.status.setText("结果回放已暂停，可拖动时间轴")
            if self.web_ready:self.web.page().runJavaScript("pauseSatelliteMotion()")
        self._sync_run_controls()

    def _advance_result_playback(self):
        if not self.loaded_result or not self.loaded_frame_indices:return
        if self.replay_render_pending_index is not None:return
        if self.worker is not None and self.result_frame_position>=len(self.loaded_frame_indices)-1:
            self.result_play_timer.stop();self.result_playing=False;self.loaded_result=False;self.loaded_frame_indices=[]
            self.follow_live=True;self.is_paused=False;self.worker.set_paused(False)
            self.start_btn.setText("仿真运行中");self.state_badge.setText("● 运行中")
            self.status.setText("历史回放已追上实时仿真，继续计算与播放")
            self._sync_run_controls();return
        next_position=(self.result_frame_position+1)%len(self.loaded_frame_indices)
        self._load_result_frame(self.loaded_frame_indices[next_position])

    def _pause_simulation(self):
        if self.loaded_result:
            self._toggle_result_playback();return
        if self.worker is None:return
        if self.is_paused:
            self._primary_action();return
        self._toggle_pause()
        if self.seek_wait_index is not None:self.worker.set_seek_target(None);self.seek_wait_index=None

    def _reset_layout(self):
        self._set_project_drawer(False); self._set_property_drawer(False)
        self.main_splitter.setSizes([52,max(600,self.width()-52),0]); self.status.setText("已恢复默认界面布局")

    def _save_layout(self):
        settings=QSettings("RXZL","SatelliteFeederSimulator"); settings.setValue("windowGeometry",self.saveGeometry()); settings.setValue("windowState",self.saveState()); settings.setValue("splitterSizes",self.main_splitter.sizes()); settings.setValue("propertyDrawerExpanded",self._drawer_expanded(self.property_panel)); settings.setValue("propertyPage",self._active_property_index); settings.setValue("projectDrawerExpanded",self._drawer_expanded(self.project_panel)); settings.setValue("projectPage",self._active_project_index); self.status.setText("当前布局已保存")

    def _restore_layout(self):
        settings=QSettings("RXZL","SatelliteFeederSimulator"); geometry=settings.value("windowGeometry"); state=settings.value("windowState"); sizes=settings.value("splitterSizes")
        if geometry:self.restoreGeometry(geometry)
        if state:self.restoreState(state)
        if sizes:self.main_splitter.setSizes([int(x) for x in sizes])
        self._active_project_index=int(settings.value("projectPage",1)); self._set_project_drawer(str(settings.value("projectDrawerExpanded","false")).lower() in ("true","1"))
        self._active_property_index=int(settings.value("propertyPage",0)); self._set_property_drawer(False)
        self.status.setText("已恢复保存的布局")

    def _toggle_panel(self,panel,width):
        if panel is self.property_panel:
            self._set_property_drawer(not self._drawer_expanded(panel)); return
        if panel is self.project_panel:
            self._set_project_drawer(not self._drawer_expanded(panel)); return
        action=self.left_panel_action if panel is self.project_panel else self.right_panel_action
        self._set_panel_visible(panel,not panel.isVisible() or panel.maximumWidth()==0,width,action)

    def _set_panel_visible(self,panel,visible,width,action):
        if visible:panel.show()
        start=panel.width() if panel.isVisible() else 0; end=width if visible else 0
        panel.setMinimumWidth(0); panel.setMaximumWidth(max(start,1))
        animation=QPropertyAnimation(panel,b"maximumWidth",self); animation.setDuration(220); animation.setStartValue(start); animation.setEndValue(end); animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        if not visible:animation.finished.connect(panel.hide)
        animation.finished.connect(lambda:self._panel_animations.remove(animation) if animation in self._panel_animations else None)
        self._panel_animations.append(animation); action.setChecked(visible); animation.start()

    def resizeEvent(self,event):
        super().resizeEvent(event); width=event.size().width()
        if not hasattr(self,"property_panel") or not hasattr(self,"right_panel_action"):return
        if width < 1350 and self._drawer_expanded(self.property_panel) and self.right_panel_action.isChecked():
            self._auto_right_collapsed=True; self._set_property_drawer(False)
        elif width >= 1450 and self._auto_right_collapsed:
            self._auto_right_collapsed=False; self._set_property_drawer(True)
        if width < 1000 and self._drawer_expanded(self.project_panel) and self.left_panel_action.isChecked():
            self._auto_left_collapsed=True; self._set_project_drawer(False)
        elif width >= 1100 and self._auto_left_collapsed:
            self._auto_left_collapsed=False; self._set_project_drawer(True)
        QTimer.singleShot(0,self._enforce_splitter_layout)

    def _update_runtime_status(self):
        if self.elapsed_phase=="preparation" and self.preparation_started_at is not None:
            seconds=max(0,int(time.perf_counter()-self.preparation_started_at));self.elapsed_label.setText(f"准备耗时 {seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        elif self.elapsed_phase=="simulation":
            elapsed=self.run_elapsed_s+(time.perf_counter()-self.run_started_at if self.run_started_at is not None else 0.0);seconds=max(0,int(elapsed));self.elapsed_label.setText(f"仿真耗时 {seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        try:
            import psutil
            if not hasattr(self,"_process_monitor"):
                self._process_monitor=psutil.Process(os.getpid());self._process_monitor.cpu_percent(None);self._child_process_monitors={}
            children={child.pid:child for child in self._process_monitor.children(recursive=True)}
            monitors={};child_cpu=0.0;child_memory=0
            for pid,child in children.items():
                monitor=self._child_process_monitors.get(pid)
                if monitor is None:monitor=child;monitor.cpu_percent(None)
                monitors[pid]=monitor
                try:child_cpu+=monitor.cpu_percent(None);child_memory+=monitor.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            self._child_process_monitors=monitors
            cpu=(self._process_monitor.cpu_percent(None)+child_cpu)/max(1,os.cpu_count() or 1)
            memory=(self._process_monitor.memory_info().rss+child_memory)/1024/1024
            process_text=f" / {len(monitors)+1}进程" if monitors else ""
            self.resource_label.setText(f"资源 CPU {cpu:.1f}%{process_text} / 内存 {memory:.0f} MB")
        except Exception:
            now_cpu=time.process_time(); now_wall=time.perf_counter(); elapsed=max(1e-6,now_wall-self._last_cpu_wall); cpu=max(0,(now_cpu-self._last_cpu_time)/elapsed*100/max(1,os.cpu_count() or 1)); self._last_cpu_time=now_cpu; self._last_cpu_wall=now_wall
            memory_text="--"
            if sys.platform=="win32":
                try:
                    import ctypes
                    from ctypes import wintypes
                    class PMC(ctypes.Structure):
                        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
                    counters=PMC(); counters.cb=ctypes.sizeof(PMC); ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counters),counters.cb); memory_text=f"{counters.WorkingSetSize/1024/1024:.0f} MB"
                except Exception:pass
            self.resource_label.setText(f"资源 CPU {cpu:.1f}% / 内存 {memory_text}")

    def _build_ui(self):
        splitter = QSplitter(); self.main_splitter=splitter; splitter.setChildrenCollapsible(False); splitter.setHandleWidth(0); self.setCentralWidget(splitter)
        project_panel = QWidget(); self.project_panel=project_panel; project_panel.setFixedWidth(52); project_panel.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Expanding); project_panel.setProperty("drawerExpanded",False); project_outer=QHBoxLayout(project_panel); project_outer.setContentsMargins(0,0,0,0); project_outer.setSpacing(2)
        self.project_rail=QWidget(); self.project_rail.setObjectName("projectRail"); self.project_rail.setFixedWidth(48); self.project_rail_layout=QVBoxLayout(self.project_rail); self.project_rail_layout.setContentsMargins(3,4,3,4); self.project_rail_layout.setSpacing(4); project_outer.addWidget(self.project_rail)
        self.project_drawer=QWidget(); self.project_drawer.hide(); project_layout=QVBoxLayout(self.project_drawer); project_layout.setContentsMargins(4,4,4,4); project_outer.addWidget(self.project_drawer,1)
        self.project_tree = QTreeWidget(); self.project_tree.setHeaderHidden(True); project_layout.addWidget(self.project_tree)
        project = QTreeWidgetItem(self.project_tree,["仿真场景"]); self.project_root=project;self.link_layer_tree=project;self.network_layer_tree=project
        network_models=QTreeWidgetItem(project,["基础模型"])
        constellation=QTreeWidgetItem(network_models,["星座建模"]); constellation.setData(0,Qt.ItemDataRole.UserRole,0)
        topology_model=QTreeWidgetItem(network_models,["星间链路建模"]); topology_model.setData(0,Qt.ItemDataRole.UserRole,1)
        gateway_model=QTreeWidgetItem(network_models,["信关站建模"]); gateway_model.setData(0,Qt.ItemDataRole.UserRole,2)
        traffic_model_item=QTreeWidgetItem(network_models,["业务建模"]); traffic_model_item.setData(0,Qt.ItemDataRole.UserRole,3)
        rain_model_item=QTreeWidgetItem(network_models,["雨衰建模"]); rain_model_item.setData(0,Qt.ItemDataRole.UserRole,4)
        scene=QTreeWidgetItem(project,["当前场景（未生成）"]);self.network_scenes_tree=scene;self.current_scene_node=scene;scene.setData(0,Qt.ItemDataRole.UserRole,0)
        scene_details=QTreeWidgetItem(scene,["星座模型"]); self.scene_tree=scene_details; scene_details.setData(0,Qt.ItemDataRole.UserRole,0)
        self.isl_tree=QTreeWidgetItem(scene,["星间链路模型"]); self.isl_tree.setData(0,Qt.ItemDataRole.UserRole,1)
        gateways=QTreeWidgetItem(scene,["信关站模型"]); self.gateway_tree=gateways; gateways.setData(0,Qt.ItemDataRole.UserRole,2)
        self.traffic_tree=QTreeWidgetItem(scene,["业务模型"]); self.traffic_tree.setData(0,Qt.ItemDataRole.UserRole,3)
        self.rain_tree=QTreeWidgetItem(scene,["雨衰模型"]); self.rain_tree.setData(0,Qt.ItemDataRole.UserRole,4)
        network_tasks=QTreeWidgetItem(project,["推演任务"])
        deployment_task=QTreeWidgetItem(network_tasks,["信关站资源配置"]); deployment_task.setData(0,Qt.ItemDataRole.UserRole,2)
        planning_task=QTreeWidgetItem(network_tasks,["站星连接规划"]); planning_task.setData(0,Qt.ItemDataRole.UserRole,5)
        scheduling_task=QTreeWidgetItem(network_tasks,["实时调度执行"]); scheduling_task.setData(0,Qt.ItemDataRole.UserRole,6)
        dynamic_view=QTreeWidgetItem(network_tasks,["动态拓扑与可见性"]); dynamic_view.setData(0,Qt.ItemDataRole.UserRole,1)
        results=QTreeWidgetItem(project,["推演结果"]); self.results_tree=results
        QTreeWidgetItem(results,["慢环规划到达与连接骨架"]);QTreeWidgetItem(results,["快环调度与切换记录"]);QTreeWidgetItem(results,["容量 / 时延联合曲线"]);QTreeWidgetItem(results,["逐跳路由与天线占用"])
        project.setExpanded(True);scene.setExpanded(True)
        self.scene_info=QLabel("尚未生成基础数据"); self.scene_info.setWordWrap(True); self.scene_info.setObjectName("sceneInfo"); self.scene_info.setStyleSheet("QLabel#sceneInfo{background:#0a2131;border:1px solid #1a617c;border-radius:5px;padding:8px;color:#a9d7e8}")
        project_layout.addWidget(self.scene_info)
        self.project_buttons=[];self._project_titles={"calculation":"链路计算","simulation":"链路仿真","constellation":"星座仿真"};self._project_targets=[project]
        self._secondary_nav_containers={};self._secondary_nav_layouts={}
        for key,title in (("calculation","链路计算"),("simulation","链路仿真"),("constellation","星座仿真")):
            button=QToolButton();button.setObjectName("verticalProjectTab");button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly);button.setText("\n".join(title));button.setCheckable(True);button.setFixedWidth(42);button.setMinimumHeight(96);button.clicked.connect(lambda checked,k=key:self._primary_workspace_clicked(k));self.project_rail_layout.addWidget(button);self.project_buttons.append(button)
            secondary=QWidget();secondary.setObjectName("secondaryProjectNav");secondary_layout=QVBoxLayout(secondary);secondary_layout.setContentsMargins(16,3,4,6);secondary_layout.setSpacing(2);secondary.hide();self.project_rail_layout.addWidget(secondary)
            self._secondary_nav_containers[key]=secondary;self._secondary_nav_layouts[key]=secondary_layout
        self.project_rail_layout.addStretch();self._active_project_index=0
        panel = QWidget(); self.property_panel=panel; panel.setFixedWidth(52); panel.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Expanding); panel.setProperty("drawerExpanded",False); layout = QHBoxLayout(panel); layout.setContentsMargins(0,0,0,0); layout.setSpacing(2)
        self.property_drawer=QWidget(); self.property_drawer.hide(); drawer_layout=QVBoxLayout(self.property_drawer); drawer_layout.setContentsMargins(6,4,4,4); self.property_title=QLabel("场景参数"); self.property_title.setObjectName("propertyTitle"); drawer_layout.addWidget(self.property_title); self.property_stack=QStackedWidget(); drawer_layout.addWidget(self.property_stack,1); layout.addWidget(self.property_drawer,1)
        self.property_rail=QWidget(); self.property_rail.setObjectName("propertyRail"); self.property_rail.setFixedWidth(48); self.property_rail_layout=QVBoxLayout(self.property_rail); self.property_rail_layout.setContentsMargins(3,4,3,4); self.property_rail_layout.setSpacing(4); layout.addWidget(self.property_rail)
        orbit = QWidget(); form = QFormLayout(orbit)
        workflow_note=QLabel("先检查星座、星间链路、信关站、业务和雨衰参数，再生成基础数据。离线规划只使用本次准备的基础数据；实时调度只执行本次生成的离线方案。")
        workflow_note.setWordWrap(True);workflow_note.setObjectName("sceneInfo");form.addRow(workflow_note)
        self.source = QComboBox(); self.source.addItems(["理想Walker星座（方案设计）", "真实星座（TLE）"]); form.addRow("星座来源", self.source)
        path_row = QHBoxLayout(); self.tle_path = QLineEdit(); self.browse_tle_btn = QPushButton("选择"); self.browse_tle_btn.clicked.connect(self._browse_tle); path_row.addWidget(self.tle_path); path_row.addWidget(self.browse_tle_btn); form.addRow("TLE文件", path_row)
        self.walker_mode=QComboBox();self.walker_mode.addItems(["多壳层自定义","单壳层自定义"]);form.addRow("Walker方案",self.walker_mode)
        self.shell_count=self._spin(1,24,4);form.addRow("壳层数量",self.shell_count)
        self.shell_table=QTableWidget(4,5);self.shell_table.setHorizontalHeaderLabels(["壳层","高度 km","倾角 °","轨道面","每轨卫星"])
        for row,values in enumerate((("L1",508,53,80,100),("L2",508,70,60,100),("L3",508,90,40,100),("L4",508,30,20,100))):
            for col,value in enumerate(values):
                item=QTableWidgetItem(str(value));item.setFlags(item.flags() if col else item.flags() & ~Qt.ItemFlag.ItemIsEditable);self.shell_table.setItem(row,col,item)
        self.shell_table.setMaximumHeight(150);form.addRow("壳层参数",self.shell_table)
        self.sat_count=self._spin(1,20000,2000); self.planes=self._spin(1,500,20); self.altitude=self._spin(100,100000,508,1," km"); self.inclination=self._spin(0,180,53,2,"°")
        self.orbit_shape=QComboBox(); self.orbit_shape.addItems(["圆轨道（e=0.0000001）", "椭圆轨道"])
        self.eccentricity=self._spin(0,0.99,0.0000001,7); self.eccentricity.setEnabled(False)
        self.orbit_shape.currentIndexChanged.connect(self._orbit_shape_changed)
        self.arg_perigee=self._spin(0,360,0,2,"°")
        self.walker_layout=QComboBox(); self.walker_layout.addItems(["Walker Delta（RAAN 360°）", "Walker Star（RAAN 180°，自动启用轨道缝隙）"])
        self.duration=self._spin(600,600,600,0," s"); self.duration.setToolTip("当前离线规划固定覆盖10分钟，共2个五分钟周期。")
        self.step=self._spin(0.1,3600,1,2," s"); self.step.setToolTip("仿真输出的时间步长；步长越小，帧数和计算耗时越多。")
        self.speed=QComboBox(); self.speed.addItems(["1×","2×"]); self.speed.setCurrentText("1×"); self.speed.setFixedWidth(72);self.speed.setToolTip("边计算边显示；倍速只调整帧间隔，不跳过仿真帧。")
        self.satellite_antennas=self._spin(1,32,4);self.satellite_channels=self._spin(1,128,4);self.satellite_channel_capacity=self._spin(0.1,1000,10,1," Gb/s");self.geo_interference=QCheckBox("纳入同频GEO/GSO干扰");self.geo_interference.setChecked(True)
        self.geo_satellite_count=self._spin(1,12,3);self.geo_center_longitude=self._spin(-180,180,110,1,"°E");self.geo_longitude_spacing=self._spin(1,60,30,1,"°");self.geo_altitude=self._spin(35000,37000,35786,0," km");self.gso_i_over_n=self._spin(-30,0,-12,1," dB");self.gso_protection_angle=self._spin(0,30,10,1,"°")
        self.isl_pattern=QComboBox(); self.isl_pattern.addItems(["4-ISL规则网格", "3-ISL固定砖墙"])
        self.seam_after_plane=self._spin(1,self.planes.value(),self.planes.value()); self.seam_after_plane.setEnabled(False)
        self.seam_after_plane.setToolTip("缝隙位于该轨道面与下一个轨道面之间；最后一面之后为第1面")
        self.planes.valueChanged.connect(self.seam_after_plane.setMaximum)
        for label,widget in [("卫星总数",self.sat_count),("轨道面数",self.planes),("Walker构型",self.walker_layout),("轨道高度",self.altitude),("轨道倾角",self.inclination),("轨道形状",self.orbit_shape),("偏心率",self.eccentricity),("近地点幅角",self.arg_perigee),("单星天线数",self.satellite_antennas),("单星通道数",self.satellite_channels),("单通道能力",self.satellite_channel_capacity)]: form.addRow(label,widget)
        form.addRow(self.geo_interference);form.addRow("参考GEO星数",self.geo_satellite_count);form.addRow("GEO中心经度",self.geo_center_longitude);form.addRow("GEO经度间隔",self.geo_longitude_spacing);form.addRow("GEO轨道高度",self.geo_altitude);form.addRow("单星GSO I/N",self.gso_i_over_n);form.addRow("GSO保护角",self.gso_protection_angle)
        self._geo_parameter_widgets=(self.geo_satellite_count,self.geo_center_longitude,self.geo_longitude_spacing,self.geo_altitude,self.gso_i_over_n,self.gso_protection_angle)
        self.geo_interference.toggled.connect(lambda enabled:[widget.setEnabled(enabled) for widget in self._geo_parameter_widgets])
        self.walker_mode.currentIndexChanged.connect(self._walker_mode_changed);self.shell_count.valueChanged.connect(self._shell_count_changed);self.shell_table.itemChanged.connect(self._walker_shells_changed);self._walker_mode_changed(0)
        self.property_stack.addWidget(orbit)
        ground = QWidget(); gl = QVBoxLayout(ground); preset_row=QHBoxLayout(); self.station_preset=QComboBox(); self.station_preset.addItems(PRESET_STATIONS); self.add_station_btn=QPushButton("添加信关站"); self.add_station_btn.clicked.connect(self._add_preset_station); preset_row.addWidget(self.station_preset); preset_row.addWidget(self.add_station_btn); gl.addLayout(preset_row)
        self.station_table=QTableWidget(0,6); self.station_table.setHorizontalHeaderLabels(["手动设置信关站","纬度","经度","高度m","天线数","信道数"]); gl.addWidget(self.station_table)
        self.remove_station_btn=QPushButton("删除信关站"); self.remove_station_btn.clicked.connect(self._remove_station); gl.addWidget(self.remove_station_btn)
        self.gateway_planning_enabled=QCheckBox();self.gateway_planning_enabled.setChecked(False);self.gateway_planning_enabled.hide()
        self.gateway_planning_mode=QComboBox();self.gateway_planning_mode.addItems(["自动规划（无需预置站点）","使用指定信关站"])
        self.gateway_planning_mode.setCurrentIndex(1);self.gateway_planning_mode.hide()
        self.gateway_max_sites=self._spin(1,100,12);self.gateway_redundancy=self._spin(1,1,1);self.gateway_redundancy.hide();self.gateway_max_antennas=self._spin(1,256,20)
        self.gateway_max_sites.hide();self.gateway_max_antennas.hide()
        self.gateway_planning_mode.currentIndexChanged.connect(self._gateway_mode_changed)
        visibility_group=QGroupBox("站星可见性约束"); gf=QFormLayout(visibility_group)
        self.elevation=self._spin(0,90,15,1,"°"); self.elevation.setSingleStep(1.0); self.elevation.setKeyboardTracking(False); self.elevation.setToolTip("默认最低工作仰角为15°；可见性由卫星实际位置计算")
        self.gsl_distance_hint=QLabel();self.gsl_distance_hint.setWordWrap(True);self.gsl_distance_hint.setStyleSheet("color:#82b8ca;padding:3px")
        self.elevation.valueChanged.connect(self._update_gsl_distance_hint);self.altitude.valueChanged.connect(self._update_gsl_distance_hint)
        gf.addRow("最低可用仰角",self.elevation);gf.addRow("参考最大斜距",self.gsl_distance_hint); gl.addWidget(visibility_group); self.property_stack.addWidget(ground)
        self._update_gsl_distance_hint()
        station_rf_group=QGroupBox("信关站链路参数");station_rf=QFormLayout(station_rf_group)
        self.gateway_eirp=self._spin(0,100,65,1," dBW");self.gateway_gt=self._spin(-20,80,30,1," dB/K");self.gateway_array_loss=self._spin(0,20,1,1," dB")
        self.satellite_eirp=self._spin(-20,80,26,1," dBW")
        station_rf.addRow("卫星下行EIRP（参考值）",self.satellite_eirp)
        station_rf.addRow("信关站接收G/T",self.gateway_gt)
        station_rf.addRow("接收系统损失",self.gateway_array_loss)
        station_rf.addRow("信关站上行EIRP（未参与下行预算）",self.gateway_eirp)
        gl.insertWidget(2,station_rf_group)
        traffic_page=QWidget(); tf=QFormLayout(traffic_page)
        self.traffic_enabled=QCheckBox("启用时空业务模型"); self.traffic_enabled.setChecked(True); tf.addRow(self.traffic_enabled)
        traffic_path_row=QHBoxLayout(); self.traffic_grid_path=QLineEdit(str(DEFAULT_TRAFFIC_GRID)); self.traffic_grid_path.setPlaceholderText("留空使用中国区域规则演示网格")
        self.browse_traffic_btn=QPushButton("选择CSV"); self.browse_traffic_btn.clicked.connect(self._browse_traffic_grid); traffic_path_row.addWidget(self.traffic_grid_path); traffic_path_row.addWidget(self.browse_traffic_btn); tf.addRow("业务网格",traffic_path_row)
        self.traffic_dense_percentile=self._spin(0,100,95,1," %"); tf.addRow("高密业务百分位",self.traffic_dense_percentile)
        self.traffic_dense_max_satellites=self._spin(4,10,4);self.traffic_dense_max_satellites.setToolTip("热点区域至少使用4颗可见接入卫星分担聚合业务，避免单颗业务卫星在最多2个馈电出口约束下形成结构性拥塞");tf.addRow("热点簇协同卫星上限",self.traffic_dense_max_satellites)
        self.traffic_cluster_radius=self._spin(1,2000,180,1," km"); tf.addRow("热点相邻判定距离",self.traffic_cluster_radius)
        self.traffic_total_gbps=self._spin(0.001,1000000,500,1," Gb/s")
        self.traffic_total_gbps.setToolTip("业务规模基准Dref。各网格人口占比乘以Dref和当地时段系数，因此某一时刻的全网总业务量通常不等于Dref。")
        tf.addRow("业务规模基准 Dref",self.traffic_total_gbps)
        self.traffic_landing_percent=self._spin(0,100,30,1," %")
        self.traffic_landing_percent.setToolTip("接入业务中需要经卫星汇聚至信关站并进入地面网络的比例。默认30%，用于使默认业务规模与默认信关站出口能力处于同一量级。")
        tf.addRow("业务落地比例",self.traffic_landing_percent)
        self.traffic_random_sigma=self._spin(0,2,0,2); tf.addRow("随机业务波动σ",self.traffic_random_sigma)
        self.traffic_outside_china_percent=self._spin(0,95,15,1," %"); tf.addRow("周边业务占比",self.traffic_outside_china_percent)
        self.traffic_outside_china_percent.setToolTip("周边区域（北纬5°–55°、东经65°–145°）占总业务的比例；其他境外区域不参与计算")
        self.priority_region_table=QTableWidget(0,4);self.priority_region_table.setHorizontalHeaderLabels(["任务区域","纬度","经度","范围 km"]);self.priority_region_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);self.priority_region_table.setMaximumHeight(150)
        self.priority_region_table.setToolTip("每次任务最多填写两个重点区域。名称、中心坐标和范围均可直接编辑。")
        self._append_priority_region("中印边境重点区域",23.7,92.5,350)
        self._append_priority_region("台湾重点区域",23.7,121.0,350)
        priority_buttons=QHBoxLayout();self.add_priority_region_btn=QPushButton("增加重点区域");self.remove_priority_region_btn=QPushButton("删除重点区域");self.add_priority_region_btn.clicked.connect(lambda:self._append_priority_region("重点区域",23.7,92.5,300));self.remove_priority_region_btn.clicked.connect(self._remove_priority_region);priority_buttons.addWidget(self.add_priority_region_btn);priority_buttons.addWidget(self.remove_priority_region_btn)
        self.priority_region_table.itemChanged.connect(self._preview_priority_regions)
        self.add_priority_region_btn.setEnabled(False)
        tf.addRow("重点任务区域",self.priority_region_table);tf.addRow(priority_buttons)
        traffic_note=QLabel("业务规模基准不是每帧固定总速率；时段系数会改变实际业务。落地需求 = 当前接入业务 × 落地比例。修改此页后需重新生成基础数据并重新规划。")
        traffic_note.setWordWrap(True); tf.addRow(traffic_note); self.property_stack.addWidget(traffic_page)
        planning_page=QWidget();planning_page_layout=QVBoxLayout(planning_page);planning_page_layout.setContentsMargins(8,8,8,8);planning_page_layout.setSpacing(10)
        planning_parameters=QGroupBox("规划参数");pf=QFormLayout(planning_parameters)
        self.planning_enabled=QCheckBox(planning_parameters);self.planning_enabled.setChecked(True);self.planning_enabled.hide()
        self.planning_period=self._spin(300,300,300,0," s");self.planning_period.setToolTip("10分钟场景分为2个五分钟批次；逐时隙方案在每个批次内每60秒复核链路，仅在收益足以抵消切换开销时换星")
        self.planning_horizon=self._spin(600,600,600,0," s");self.planning_horizon.setToolTip("每次离线规划覆盖完整10分钟场景")
        self.planning_slot=self._spin(300,300,300,0," s");self.planning_slot.hide()
        self.planning_capacity_reserve=self._spin(0,100,20,1," %");self.planning_capacity_reserve.setToolTip("规划容量目标 = 落地业务 × (1 + 容量余量)")
        pf.addRow("方案生效间隔",self.planning_period);pf.addRow("方案覆盖时长",self.planning_horizon);pf.addRow("规划容量余量",self.planning_capacity_reserve)
        self.planning_strategy=QComboBox();self.planning_strategy.addItem("容量可行优先时延", "legacy");self.planning_strategy.addItem("容量时延加权", "window_margin");self.planning_strategy.addItem("五分钟连续规划·空间雨强场", "slot_tracking")
        self.planning_strategy.setCurrentIndex(2)
        self.feeder_link_mode=QComboBox()
        self.feeder_link_mode.addItem("单星单馈电链路（现有方案）","single")
        self.feeder_link_mode.addItem("单星双馈电链路（同站或跨站）","dual")
        self.feeder_link_mode.setToolTip("每颗馈电卫星最多两条独立链路，以正交极化建模；可接同站或不同站，并分别占用站端天线与通道。")
        self.planning_strategy.setToolTip("逐时隙方案每60秒选择馈电星，并约束同一天线与上一时隙的指向变化；该约束跨越五分钟规划周期。")
        self.planning_capacity_weight=self._spin(0,100,50,0," %")
        self.planning_capacity_weight.setToolTip("容量权重；时延权重自动取剩余百分比。固定方案使用五分钟窗口速率；逐时隙方案使用当前时隙链路速率。")
        self.planning_capacity_weight.setEnabled(True)
        pf.addRow("馈电链路方案",self.feeder_link_mode)
        self.planning_strategy.currentIndexChanged.connect(lambda: self.planning_capacity_weight.setEnabled(self.planning_strategy.currentData() in ("window_margin","slot_tracking")))
        pf.addRow("选星策略",self.planning_strategy);pf.addRow("容量权重",self.planning_capacity_weight)
        self.max_slot_pointing_change=self._spin(1,90,30,1," °/时隙")
        self.pointing_limit_mode=QComboBox();self.pointing_limit_mode.addItem("按设备能力校核","hardware");self.pointing_limit_mode.addItem("同时限制视线夹角","angle")
        self.pointing_limit_mode.setToolTip("默认按轴转速、切换时间和电子扫描范围校核；选择角度限制后，另加一个可配置的视线夹角上限。")
        self.pointing_limit_mode.currentIndexChanged.connect(lambda _index:self._refresh_antenna_switch_controls())
        self.max_slot_pointing_change.setToolTip("仅在启用额外角度限制时使用。30°是可比较的规划假设，不是机械或电子天线的通用极限。")
        pf.addRow("切换可行性校核",self.pointing_limit_mode)
        pf.addRow("额外视线夹角上限",self.max_slot_pointing_change)
        self.antenna_steering_type=QComboBox();self.antenna_steering_type.addItem("机械双轴转动","mechanical");self.antenna_steering_type.addItem("电子波束切换","electronic")
        self.antenna_az_speed=self._spin(.1,90,12,1," °/s")
        self.antenna_el_speed=self._spin(.1,90,12,1," °/s")
        self.antenna_az_accel=self._spin(.1,90,6,1," °/s²")
        self.antenna_el_accel=self._spin(.1,90,6,1," °/s²")
        self.antenna_acquisition=self._spin(0,30,1,1," s")
        self.antenna_electronic_latency=self._spin(.1,10000,20,1," ms")
        self.antenna_electronic_scan=self._spin(1,90,60,1," °")
        self.antenna_switch_window=self._spin(.1,60,10,1," s")
        for widget in (self.antenna_az_speed,self.antenna_el_speed,self.antenna_az_accel,self.antenna_el_accel,self.antenna_acquisition,self.antenna_electronic_latency,self.antenna_electronic_scan,self.antenna_switch_window):
            widget.setToolTip("示例设备参数，请按实际天线规格填写；切星可行性由切换耗时与时间窗比较。")
        self.antenna_electronic_scan.setToolTip("电子阵列波束相对天顶安装法线的最大扫描角。默认60°仅为示例，请按实际天线安装和扫描范围设置。")
        self.antenna_steering_type.currentIndexChanged.connect(lambda _index:self._refresh_antenna_switch_controls())
        self._refresh_antenna_switch_controls()
        pf.addRow("天线指向方式",self.antenna_steering_type)
        pf.addRow("机械方位轴转速",self.antenna_az_speed)
        pf.addRow("机械俯仰轴转速",self.antenna_el_speed)
        pf.addRow("机械方位轴加速度",self.antenna_az_accel)
        pf.addRow("机械俯仰轴加速度",self.antenna_el_accel)
        pf.addRow("机械捕获时间",self.antenna_acquisition)
        pf.addRow("电子波束切换延时",self.antenna_electronic_latency)
        pf.addRow("电子扫描离天顶上限",self.antenna_electronic_scan)
        pf.addRow("可用切换时间窗",self.antenna_switch_window)
        planning_page_layout.addWidget(planning_parameters);planning_page_layout.addStretch();self.property_stack.addWidget(planning_page)
        scheduling_page=QWidget();scheduling_page_layout=QVBoxLayout(scheduling_page);scheduling_page_layout.setContentsMargins(8,8,8,8);scheduling_page_layout.setSpacing(10)
        scheduling_parameters=QGroupBox("调度参数");sf=QFormLayout(scheduling_parameters)
        self.fast_evaluation_period=self._spin(.1,60,1,1," s");self.fast_adjust_period=self._spin(1,1,1,1," s")
        self.route_update_period=self._spin(1,3600,15,1," s")
        self.switching_loss=self._spin(0,100,0,1," %");self.switching_loss.hide()
        self.offline_rain_grade=QComboBox();self.offline_rain_grade.addItem("请先生成离线规划方案",None);self.offline_rain_grade.setEnabled(False)
        self.offline_rain_grade.setToolTip("从本次生成的规划方案中选择执行雨况；逐时隙方案每五分钟含5个一分钟子方案，仿真按时刻自动切换")
        self.offline_rain_grade.currentIndexChanged.connect(self._select_offline_rain_grade)
        self.fast_evaluation_period.editingFinished.connect(self._apply_scheduling_parameters)
        self.fast_adjust_period.editingFinished.connect(self._apply_scheduling_parameters)
        sf.addRow("选择规划方案",self.offline_rain_grade)
        sf.addRow("链路状态检测周期",self.fast_evaluation_period);sf.addRow("不可达业务寻址周期",self.fast_adjust_period)
        scheduling_page_layout.addWidget(scheduling_parameters);scheduling_page_layout.addStretch();self.property_stack.addWidget(scheduling_page)
        link_parameters=QGroupBox("馈电链路能力");lf=QFormLayout(link_parameters)
        self.feeder_bandwidth=self._spin(1,100000,500,1," MHz");self.snr_margin=self._spin(0,20,1,1," dB")
        self.feeder_frequency=self._spin(1,100,39,1," GHz")
        self.feeder_rolloff=self._spin(0,.50,.20,2)
        lf.addRow("馈电下行频率（参考值）",self.feeder_frequency)
        lf.addRow("成形滚降系数",self.feeder_rolloff)
        lf.addRow("单信道占用带宽",self.feeder_bandwidth);lf.addRow("Es/N0保护余量",self.snr_margin)
        modcod_path_row=QHBoxLayout();self.modcod_table_path=QLineEdit();self.modcod_table_path.setPlaceholderText("留空使用默认表")
        self.browse_modcod_btn=QPushButton("选择CSV");self.browse_modcod_btn.clicked.connect(self._browse_modcod_table);modcod_path_row.addWidget(self.modcod_table_path);modcod_path_row.addWidget(self.browse_modcod_btn);lf.addRow("Es/N0—速率表",modcod_path_row)
        modcod_text="\n".join(f"{row.name}：Es/N0≥{row.minimum_snr_db:g} dB，η={row.spectral_efficiency:g}" for row in S2_AND_S2X_MODCOD_TABLE)
        modcod_label=QLabel(f"默认正常帧：DVB-S2 {len(DEFAULT_MODCOD_TABLE)} 种；DVB-S2X {len(S2_AND_S2X_MODCOD_TABLE)-len(DEFAULT_MODCOD_TABLE)} 种。逐时隙方案同时使用两套。");modcod_label.setWordWrap(True);modcod_label.setToolTip(modcod_text);modcod_label.setStyleSheet("background:#0a2131;border:1px solid #1a617c;padding:8px;color:#bfe8f5")
        lf.addRow(modcod_label)
        budget_note=QLabel("参考下行预算：Es/N0 = 卫星EIRP + 信关站G/T − 自由空间损耗 − 接收系统损失 − 雨衰 − 干扰 + 228.6 − 10log10(符号率Hz)。假设理想跟踪，指向损失为0；卫星EIRP需用设备实测值校准。")
        budget_note.setWordWrap(True);lf.addRow(budget_note);gl.insertWidget(3,link_parameters)
        self.lat_limit=self._spin(0,90,90,1,"°"); self.max_isl=self._spin(500,10000,2000,0," km")
        self.max_isl.setKeyboardTracking(False)
        self.max_isl.setToolTip("星间链路的距离上限。相邻卫星间距离超过此值时，该ISL不参与规划与实时拓扑；默认2000 km。")
        self.lat_limit.setToolTip("异轨ISL两端卫星的纬度上限；90°表示不因纬度额外截断。实际链路仍受距离与地球遮挡约束。")
        self._lat_limit_auto=True;self._setting_lat_limit=False
        self.lat_limit.valueChanged.connect(self._latitude_limit_changed)
        self.inclination.valueChanged.connect(self._sync_default_latitude_limit)
        self._sync_default_latitude_limit()
        isl_page=QWidget();isl_form=QFormLayout(isl_page)
        isl_form.addRow("链路构型",self.isl_pattern);isl_form.addRow("异轨ISL纬度上限",self.lat_limit);isl_form.addRow("星间链路距离上限",self.max_isl)
        isl_note=QLabel("同轨面连接前后邻星；异轨面连接相邻轨道面。每帧按纬度、星间距离和地球遮挡重新判断链路。距离上限是有效链路约束，不是画线长度设置。")
        isl_note.setWordWrap(True);isl_form.addRow(isl_note);self.property_stack.insertWidget(1,isl_page)
        rain_page=QWidget();rain_page_layout=QVBoxLayout(rain_page)
        rain_page_layout.setContentsMargins(0,0,0,0)
        self.rain_enabled=QCheckBox("启用雨衰模型");self.rain_enabled.setChecked(True)
        self.rain_source=QComboBox();self.rain_source.addItems(["合成日期变化雨况（未标定）", "天气预报"])
        self.rain_source.setCurrentIndex(0)
        self.rain_sense=QComboBox();self.rain_sense.addItems(["无感知 σ=0.50","站级感知 σ=0.35","天线级感知 σ=0.20","天线级 + CQI σ=0.12"]);self.rain_sense.setCurrentIndex(2)
        self.rain_forecast=self._spin(0,48,2,1," h");self.rain_p90=QCheckBox("规划采用P90预测上界");self.rain_p90.setChecked(True)
        self.property_stack.insertWidget(4,rain_page)
        # 地图显示已迁入 Cesium；该隐藏页仍保存 Python 侧默认值，必须有持久父对象。
        display=QWidget(self); display.hide(); self._display_defaults_page=display; df=QFormLayout(display)
        self.center_plane=self._spin(1,500,1); self.center_plane.setToolTip("轨道面从1开始编号")
        self.center_plane.setMaximum(self.planes.value())
        self.planes.valueChanged.connect(self.center_plane.setMaximum)
        self.display_planes=QComboBox(); self.display_planes.addItems(["邻近3个轨道面", "邻近5个轨道面", "全部轨道面"])
        self.center_plane.valueChanged.connect(self._plane_filter_changed)
        self.display_planes.currentIndexChanged.connect(self._plane_filter_changed)
        df.addRow("中心轨道面",self.center_plane); df.addRow("显示范围",self.display_planes)
        self.show_sat=QCheckBox("卫星"); self.show_same=QCheckBox("同轨ISL"); self.show_cross=QCheckBox("异轨ISL"); self.show_gsl=QCheckBox("地球站—可见卫星 GSL连线"); self.show_motion=QCheckBox("卫星轨迹方向箭头"); self.show_labels=QCheckBox("轨道/卫星编号（放大后显示）")
        for w in (self.show_sat,self.show_same,self.show_cross,self.show_gsl,self.show_motion,self.show_labels):
            w.setChecked(True); w.toggled.connect(self._layer_changed); df.addRow(w)
        # 显示选项改由 Cesium 地图右上角直接控制；控件保留为后台默认值。
        self.property_buttons=[]
        for index,title in enumerate(("星座建模","星间链路建模","信关站建模","业务建模","雨衰建模","离线规划","实时调度")):
            button=QToolButton(); button.setObjectName("verticalPropertyTab"); button.setText("\n".join(title)); button.setCheckable(True); button.setFixedWidth(42); button.setMinimumHeight(92); button.clicked.connect(lambda checked,i=index:self._select_property_drawer(i)); self.property_rail_layout.addWidget(button); self.property_buttons.append(button)
        self.property_rail_layout.addStretch(); self._active_property_index=0
        self.display_planes.setCurrentIndex(2)
        self.scenario_edit_widgets=[self.source,self.tle_path,self.browse_tle_btn,self.walker_mode,self.shell_count,self.shell_table,self.sat_count,self.planes,self.walker_layout,self.altitude,self.inclination,self.orbit_shape,self.eccentricity,self.arg_perigee,self.satellite_antennas,self.satellite_channels,self.satellite_channel_capacity,self.geo_interference,self.geo_satellite_count,self.geo_center_longitude,self.geo_longitude_spacing,self.geo_altitude,self.gso_i_over_n,self.gso_protection_angle,self.duration,self.step,self.isl_pattern,self.station_preset,self.add_station_btn,self.station_table,self.remove_station_btn,self.gateway_planning_enabled,self.gateway_planning_mode,self.gateway_max_sites,self.gateway_redundancy,self.gateway_max_antennas,self.elevation,self.gateway_eirp,self.gateway_gt,self.gateway_array_loss,self.satellite_eirp,self.feeder_frequency,self.feeder_rolloff,self.lat_limit,self.max_isl,self.traffic_enabled,self.traffic_grid_path,self.browse_traffic_btn,self.traffic_dense_percentile,self.traffic_dense_max_satellites,self.traffic_cluster_radius,self.traffic_total_gbps,self.traffic_landing_percent,self.traffic_random_sigma,self.traffic_outside_china_percent,self.priority_region_table,self.add_priority_region_btn,self.remove_priority_region_btn,self.rain_enabled,self.rain_source,self.rain_sense,self.rain_forecast,self.rain_p90,self.feeder_bandwidth,self.snr_margin,self.modcod_table_path,self.browse_modcod_btn]
        compute_label=QLabel("数据准备进度 / 当前仿真时间位置")
        compute_label.setToolTip("生成阶段显示TLE、轨道对象和ISL候选的准备进度；播放后显示当前时间帧位置")
        self.compute_progress=QProgressBar(); self.compute_progress.setMaximumWidth(180)
        transfer_label=QLabel("当前帧送显进度（Python → Cesium）")
        transfer_label.setToolTip("当前时间帧的卫星、ISL和GSL数据分块传入地图的进度，不是网络下载进度")
        self.transfer_progress=QProgressBar(); self.transfer_progress.setMaximumWidth(150); self.status=QLabel("等待开始");self.status.setWordWrap(False);self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        right=QWidget(); right.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding); right_layout=QVBoxLayout(right); right_layout.setContentsMargins(0,0,0,0); right_layout.setSpacing(4)
        self.web=QWebEngineView(); self.web.page().setBackgroundColor(QColor("#07131f")); right_layout.addWidget(self.web,1)
        playback=QHBoxLayout()
        self.timeline=SeekSlider(Qt.Orientation.Horizontal); self.timeline.setEnabled(False); self.timeline.setRange(0,0);self.timeline.setStyleSheet("QSlider::groove:horizontal{height:5px;background:#17384a;border-radius:2px}QSlider::sub-page:horizontal{background:#00cfe8;border-radius:2px}QSlider::handle:horizontal{width:16px;margin:-6px 0;background:#ff3b4f;border:2px solid #ffd5da;border-radius:8px}")
        self.timeline.sliderPressed.connect(self._timeline_pressed);self.timeline.sliderMoved.connect(self._timeline_moved); self.timeline.sliderReleased.connect(self._timeline_released)
        self.timeline_label=QLabel("t=0 s"); self.timeline_label.setMinimumWidth(82)
        self.elapsed_label=QLabel("准备耗时 00:00:00");self.elapsed_label.setMinimumWidth(145)
        self.timezone_display=QComboBox();self.timezone_display.addItem("UTC",0);self.timezone_display.addItem("北京时间",8)
        self.timezone_display.setFixedWidth(92);self.timezone_display.setToolTip("切换时间显示；仿真历元和计算保持不变")
        self.timezone_display.currentIndexChanged.connect(self._update_absolute_time_display)
        self.absolute_time_label=QLabel("--");self.absolute_time_label.setMinimumWidth(205)
        self.speed.currentTextChanged.connect(self._speed_changed)
        playback.addWidget(QLabel("时间")); playback.addWidget(self.timeline,1)
        playback.addWidget(self.timezone_display);playback.addWidget(self.absolute_time_label)
        right_layout.addLayout(playback)
        view_tabs=CenteredTabWidget(); self.view_tabs=view_tabs; view_tabs.setObjectName("mainWorkspaceTabs")
        view_tabs.segmentWidget().setObjectName("mainSegmentGroup")
        planning_page=QWidget();planning_layout=QVBoxLayout(planning_page);planning_layout.setContentsMargins(0,0,0,0)
        self.planning_tabs=CenteredTabWidget();self.planning_tabs.setObjectName("planningWorkspaceTabs")
        self.planning_tabs.segmentWidget().setObjectName("planningSegmentGroup")
        planning_layout.addWidget(self.planning_tabs)
        planning_map=QWidget();self.planning_map_layout=QVBoxLayout(planning_map);self.planning_map_layout.setContentsMargins(0,0,0,0)
        input_map=QWidget();self.input_map_layout=QVBoxLayout(input_map);self.input_map_layout.setContentsMargins(0,0,0,0)
        self.planning_results=PlanningResultsWidget()
        self.planning_resources=PlanningResourceWidget()
        self.planning_evaluation=PlanningEvaluationWidget();self.result_chart=self.planning_evaluation.chart
        self._syncing_gateway_scope=False;self.selected_result_gateway=None
        for selector in (self.planning_results.gateway_scope,self.planning_resources.gateway_scope,self.planning_evaluation.gateway_scope):
            selector.currentChanged.connect(lambda _index,source=selector:self._sync_result_gateway_scope(source))
        self.planning_tabs.addTab(planning_map,"调度态势")
        plan_scroll=QScrollArea();plan_scroll.setWidgetResizable(True)
        plan_scroll.setFrameShape(QScrollArea.Shape.NoFrame);plan_scroll.setWidget(self.planning_results)
        self.planning_tabs.addTab(plan_scroll,"规划方案")
        self.planning_tabs.addTab(self.planning_resources,"调度执行")
        self.planning_tabs.addTab(self.planning_evaluation,"效能评估")
        self.planning_tabs.addTab(input_map,"拓扑与业务")
        self.rain_forecast_view=RainForecastWidget()
        rain_page_layout.addWidget(self.rain_forecast_view)
        self.rain_forecast_view.attach_controls(self.rain_enabled,self.rain_source)
        self.rain_forecast_view.forecast_loaded.connect(self._forecast_loaded)
        self.rain_forecast_view.month_time_selected.connect(self._set_start_from_monthly_rain)
        self.rain_forecast_view.history_mode=False
        self.rain_forecast_view.source.setCurrentIndex(1 if self.rain_source.currentIndex()==1 else 0)
        self.rain_source.currentIndexChanged.connect(self._rain_source_changed)
        self._rain_source_changed(self.rain_source.currentIndex())
        self._workspace_groups={"constellation":[],"calculation":[],"simulation":[]}
        self.base_parameter_status=[]
        base_titles=("星座模型","星间链路","信关站","业务模型","雨衰模型")
        base_page=QWidget();base_column=QVBoxLayout(base_page);base_column.setContentsMargins(8,8,8,8);base_column.setSpacing(8)
        self.base_tabs=GatewayScopeTabs();self.base_tabs.setExpanding(True);base_column.addWidget(self.base_tabs)
        self.base_stack=QStackedWidget();base_column.addWidget(self.base_stack,1)
        for title in base_titles:
            page=self.property_stack.widget(0);self.property_stack.removeWidget(page)
            scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidget(page);self.base_stack.addWidget(scroll);self.base_tabs.addItem(title)
        self.base_tabs.currentChanged.connect(self.base_stack.setCurrentIndex)
        self.base_tabs.currentChanged.connect(lambda index:setattr(self,"_active_property_index",index))
        self.base_tabs.currentChanged.connect(lambda index:self._refresh_rain_view() if index==4 else None)
        status=QLabel();status.setWordWrap(True);status.setMinimumHeight(48)
        base_column.addWidget(status);self.base_parameter_status.append(status)
        base_index=view_tabs.addTab(base_page,"基础参数");self._workspace_groups["constellation"].append(base_index)
        self._property_workspace_indexes=[base_index]*5
        for title in ("规划参数","调度参数"):
            page=self.property_stack.widget(0);self.property_stack.removeWidget(page)
            scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setWidget(page)
            index=view_tabs.addTab(scroll,title);self._workspace_groups["constellation"].append(index);self._property_workspace_indexes.append(index)
        self._result_workspace_index=view_tabs.addTab(planning_page,"仿真结果")
        # 组内索引仍以结果页为默认入口；屏幕上的导航顺序则先模型与参数，
        # 最后显示仿真结果。
        self._workspace_groups["constellation"]=[self._result_workspace_index]+self._workspace_groups["constellation"]
        try:
            for title,page in create_calculation_pages(view_tabs):
                self._workspace_groups["calculation"].append(view_tabs.addTab(page,title))
            for title,page in create_simulation_pages(view_tabs):
                self._workspace_groups["simulation"].append(view_tabs.addTab(page,title))
                if hasattr(page,"model_requested"):
                    page.model_requested.connect(self._open_channel_model)
        except Exception as exc:
            for group in ("calculation","simulation"):
                error_page=QLabel(f"链路工程加载失败\n{type(exc).__name__}: {exc}");error_page.setAlignment(Qt.AlignmentFlag.AlignCenter);error_page.setStyleSheet("color:#ff7b89;font-size:14px")
                self._workspace_groups[group].append(view_tabs.addTab(error_page,"加载失败"))
        view_tabs.setNavigationVisible(False)
        self.planning_tabs.setNavigationVisible(False)
        self.workspace_context_nav=QStackedWidget();self.workspace_context_nav.setObjectName("workspaceContextNav");self.workspace_context_nav.setMaximumHeight(34)
        planning_context=QWidget();planning_context.setObjectName("contextNavPage");planning_context_layout=QHBoxLayout(planning_context);planning_context_layout.setContentsMargins(0,0,0,0);planning_context_layout.addWidget(self.planning_tabs.segmentWidget())
        self.workspace_context_nav.addWidget(planning_context)
        view_tabs.addNavigationWidget(self.workspace_context_nav)
        self._secondary_workspace_buttons={}
        self._secondary_button_group=QButtonGroup(self);self._secondary_button_group.setExclusive(True)
        for group,indexes in self._workspace_groups.items():
            group_buttons=[]
            for local_index,page_index in enumerate(indexes):
                title=view_tabs._buttons[page_index].text()
                button=QToolButton();button.setObjectName("secondaryProjectTab");button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly);button.setText(title);button.setCheckable(True);button.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed);button.setMinimumHeight(34)
                button.clicked.connect(lambda checked,k=group,i=local_index:self._switch_primary_workspace(k,i,True))
                self._secondary_button_group.addButton(button);self._secondary_nav_layouts[group].addWidget(button);group_buttons.append(button)
            self._secondary_workspace_buttons[group]=group_buttons
        self.map_workspace=right;self.planning_map_layout.addWidget(self.map_workspace)
        view_tabs.currentChanged.connect(self._central_workspace_changed)
        self.planning_tabs.currentChanged.connect(self._planning_subtab_changed)
        panel.hide();panel.setFixedWidth(0)
        splitter.addWidget(project_panel); splitter.addWidget(view_tabs); splitter.addWidget(panel)
        splitter.setStretchFactor(0,0); splitter.setStretchFactor(1,1); splitter.setStretchFactor(2,0)
        self.busy_overlay=BusyOverlay(view_tabs);view_tabs.busy_overlay=self.busy_overlay
        self.project_tree.itemClicked.connect(self._project_item_selected)

        import_scene=self._action("导入场景",QStyle.StandardPixmap.SP_ArrowDown,self._import_scene_config); export_scene=self._action("导出场景",QStyle.StandardPixmap.SP_ArrowUp,self._export_scene_config)
        prepare_action=self._action("生成基础数据",QStyle.StandardPixmap.SP_DriveHDIcon,self.start_simulation);self.prepare_btn=prepare_action
        prepare_action.setToolTip("按当前场景参数生成或复用轨道、业务基础数据。修改星座、信关站、业务或链路参数后，需要重新生成。")
        offline_plan_action=self._action("离线规划",QStyle.StandardPixmap.SP_FileDialogDetailedView,self._run_offline_planning);self.offline_plan_btn=offline_plan_action;self.offline_plan_btn.setEnabled(False)
        offline_plan_action.setToolTip("使用当前已准备的基础数据生成或复用离线方案；空间雨强场生成18个方案。")
        run_action=self._action("开始仿真",QStyle.StandardPixmap.SP_MediaPlay,self._primary_action); self.start_btn=run_action;self.start_btn.setEnabled(False)
        run_action.setToolTip("按「调度参数」中选择的雨况方案运行仿真；需先完成基础数据和离线规划。运行时每帧更新链路状态。")
        run_all_action=self._action("一键运行",QStyle.StandardPixmap.SP_MediaPlay,self._run_all_stages);self.run_all_btn=run_all_action;self.run_all_btn.setToolTip("按当前场景参数依次生成基础数据、离线规划方案并启动仿真；仿真使用「调度参数」里选择的雨况方案。")
        pause_action=self._action("暂停",QStyle.StandardPixmap.SP_MediaPause,self._pause_simulation);self.pause_btn=pause_action;self.pause_btn.setEnabled(False)
        stop_action=self._action("结束",QStyle.StandardPixmap.SP_MediaStop,self.stop_simulation); self.stop_btn=stop_action; self.stop_btn.setEnabled(False)
        save_layout=self._action("保存当前布局",QStyle.StandardPixmap.SP_DialogSaveButton,self._save_layout); restore_layout=self._action("加载保存布局",QStyle.StandardPixmap.SP_DialogOpenButton,self._restore_layout); reset_layout=self._action("恢复默认布局",QStyle.StandardPixmap.SP_BrowserReload,self._reset_layout)
        save_simulation_data_action=self._action("保存仿真数据",QStyle.StandardPixmap.SP_DialogSaveButton,self._save_simulation_data);save_simulation_data_action.setToolTip("导出当前调度执行和效能评估页面的摘要、表格与趋势图")
        export_action=self._action("导出基础数据",QStyle.StandardPixmap.SP_DialogSaveButton,self.export_basic_data); export_tables_action=self._action("导出全部表格",QStyle.StandardPixmap.SP_DialogSaveButton,self._export_all_result_tables); about_action=self._action("关于",QStyle.StandardPixmap.SP_MessageBoxInformation,lambda:QMessageBox.information(self,"关于","星地馈电链路与星座仿真验证系统\n链路计算、链路仿真与星座仿真一体化工作台"))
        scene_menu=self.menuBar().addMenu("场景"); scene_menu.addActions([import_scene,export_scene])
        simulation_menu=self.menuBar().addMenu("仿真"); simulation_menu.addActions([prepare_action,offline_plan_action,run_action,run_all_action,pause_action,stop_action])
        data_menu=self.menuBar().addMenu("数据"); data_menu.addAction(save_simulation_data_action); data_menu.addSeparator(); data_menu.addActions([export_action,export_tables_action])
        view_menu=self.menuBar().addMenu("视图"); view_menu.addActions([save_layout,restore_layout,reset_layout])
        self.fullscreen_action=QAction("全屏显示",self);self.fullscreen_action.setCheckable(True);self.fullscreen_action.setShortcut("F11");self.fullscreen_action.triggered.connect(self.set_fullscreen);view_menu.addAction(self.fullscreen_action)
        self.exit_fullscreen_action=QAction("退出全屏",self);self.exit_fullscreen_action.setShortcut("Esc");self.exit_fullscreen_action.setEnabled(False);self.exit_fullscreen_action.triggered.connect(self.exit_fullscreen);self.addAction(self.exit_fullscreen_action)
        self.left_panel_action=self._action("工程抽屉",QStyle.StandardPixmap.SP_DirIcon,lambda:self._toggle_panel(self.project_panel,300)); self.left_panel_action.setCheckable(True); self.left_panel_action.setChecked(False)
        self.right_panel_action=self._action("参数页",QStyle.StandardPixmap.SP_FileDialogContentsView,lambda:self._switch_primary_workspace("constellation",1)); self.right_panel_action.setVisible(False)
        view_menu.addSeparator(); view_menu.addAction(self.left_panel_action)
        help_menu=self.menuBar().addMenu("帮助"); help_menu.addAction(about_action)
        toolbar=QToolBar("星座仿真",view_tabs);self.constellation_toolbar=toolbar
        toolbar.setObjectName("mainToolbar");toolbar.setMovable(False);toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        view_tabs.setHeaderWidget(toolbar)
        icon_dir=Path(__file__).with_name("assets")
        for action,name in ((import_scene,"tle-import.svg"),(export_scene,"export.svg"),(run_all_action,"run.svg"),(prepare_action,"prepare-data.svg"),(offline_plan_action,"offline-plan.svg"),(run_action,"run.svg"),(pause_action,"pause.svg"),(stop_action,"stop.svg"),(save_simulation_data_action,"export.svg"),(export_action,"export.svg"),(export_tables_action,"export.svg")):
            icon_file=icon_dir/name
            if icon_file.exists():action.setIcon(QIcon(str(icon_file)))
        toolbar.addActions([prepare_action,offline_plan_action,run_action,run_all_action]);toolbar.addSeparator()
        toolbar.addActions([pause_action,stop_action]);toolbar.addSeparator();toolbar.addAction(save_simulation_data_action);toolbar.addSeparator()
        start_beijing=datetime.now(timezone(timedelta(hours=8)))+timedelta(minutes=10)
        saved_start=QSettings("RXZL","SatelliteFeederSimulator").value("simulationStartLocal","")
        initial_start=QDateTime.fromString(str(saved_start),"yyyy-MM-dd HH:mm") if saved_start else QDateTime()
        # A remembered start from a previous day is stale for a new live scenario.
        # Explicitly imported historical scenarios can still set their own epoch.
        if not initial_start.isValid() or initial_start.date()<QDateTime.currentDateTime().date():
            initial_start=QDateTime.fromString(start_beijing.strftime("%Y-%m-%d %H:%M"),"yyyy-MM-dd HH:mm")
        self.simulation_start=QDateTimeEdit(initial_start)
        QSettings("RXZL","SatelliteFeederSimulator").setValue("simulationStartLocal",initial_start.toString("yyyy-MM-dd HH:mm"))
        self.simulation_start.setDisplayFormat("yyyy-MM-dd HH:mm");self.simulation_start.setCalendarPopup(True)
        self.simulation_start.setMinimumWidth(152);self.simulation_start.setToolTip("仿真起始时间（北京时间）。运行期间可编辑，修改用于下次仿真；当前运行仍使用已启动的时间。")
        self.simulation_start.dateTimeChanged.connect(self.rain_forecast_view.online_start.setDateTime)
        self.simulation_start.dateTimeChanged.connect(self._refresh_scene_preview)
        self.simulation_start.dateTimeChanged.connect(lambda _value:self._refresh_rain_start_time())
        self.simulation_start.dateTimeChanged.connect(lambda value:QSettings("RXZL","SatelliteFeederSimulator").setValue("simulationStartLocal",value.toString("yyyy-MM-dd HH:mm")))
        self.rain_forecast_view.online_start.setDateTime(self.simulation_start.dateTime())
        self.duration.setMaximumWidth(92);self.step.setMaximumWidth(82)
        toolbar.addWidget(QLabel("起始时间"));toolbar.addWidget(self.simulation_start);toolbar.addSeparator()
        toolbar.addWidget(QLabel("时长"));toolbar.addWidget(self.duration);toolbar.addWidget(QLabel("步进"));toolbar.addWidget(self.step);toolbar.addWidget(QLabel("倍速"));toolbar.addWidget(self.speed)
        status_bar=self.statusBar();status_bar.setSizeGripEnabled(False);status_bar.setFixedHeight(36)
        self.state_badge=QLabel("● 就绪");self.cache_status_label=QLabel("缓存 --");self.cache_status_label.setMaximumWidth(145);self.cache_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter);self.cache_status_label.setStyleSheet("QLabel{color:#ff6675;background:#35131b;border:1px solid #ff3b4f;border-radius:3px;padding:3px 8px;font-weight:700}");self.cache_status_label.setToolTip("悬停查看各模型缓存状态"); self.resource_label=QLabel("资源 CPU -- / 内存 --"); self.alert_label=QLabel("告警 0")
        for widget in (self.state_badge,self.cache_status_label,self.resource_label,self.alert_label): widget.setObjectName("statusSegment")
        status_bar.addWidget(self.state_badge); status_bar.addWidget(self.status,1);status_bar.addPermanentWidget(self.cache_status_label); status_bar.addPermanentWidget(QLabel("计算")); status_bar.addPermanentWidget(self.compute_progress); status_bar.addPermanentWidget(QLabel("传输")); status_bar.addPermanentWidget(self.transfer_progress); status_bar.addPermanentWidget(self.resource_label); status_bar.addPermanentWidget(self.alert_label)
        for name in ("佳木斯","北京","喀什","拉萨","三亚"):
            self._append_station(name,*PRESET_STATIONS[name],alt=PRESET_STATION_ALTITUDES_M.get(name,0.))
        for widget in (self.source,self.sat_count,self.planes,self.duration,self.step):
            signal=widget.currentIndexChanged if isinstance(widget,QComboBox) else widget.valueChanged
            signal.connect(self._refresh_scene_preview)
        for widget in self.scenario_edit_widgets:
            for signal_name in ("valueChanged","currentIndexChanged","toggled","textChanged","itemChanged"):
                signal=getattr(widget,signal_name,None)
                if signal is not None:signal.connect(self._refresh_parameter_actions)
        self.station_table.itemChanged.connect(self._station_item_changed)
        self._gateway_mode_changed(self.gateway_planning_mode.currentIndex())
        self._refresh_scene_preview()
        self._switch_primary_workspace("constellation")

    def _primary_workspace_clicked(self,key):
        if getattr(self,"_active_primary_workspace",None)==key and self._secondary_nav_containers[key].isVisible():
            self._set_secondary_navigation(False);return
        self._switch_primary_workspace(key,0,True)

    def _set_secondary_navigation(self,expanded):
        active=getattr(self,"_active_primary_workspace",None)
        for key,container in self._secondary_nav_containers.items():container.setVisible(expanded and key==active)
        width=168 if expanded else 48
        self.project_rail.setFixedWidth(width)
        if not self._drawer_expanded(self.project_panel):self.project_panel.setFixedWidth(width)
        for key,button in zip(("calculation","simulation","constellation"),self.project_buttons):
            button.setChecked(key==getattr(self,"_active_primary_workspace",None))
            if expanded:button.setText(("▼  " if key==active else "▶  ")+self._project_titles[key])
            else:button.setText("\n".join(self._project_titles[key]))
            button.setFixedWidth(width-6 if expanded else 42);button.setMinimumHeight(44 if expanded else 96)
        self._enforce_splitter_layout()
    def _switch_primary_workspace(self,key,index_in_group=0,expand_navigation=False):
        groups=getattr(self,"_workspace_groups",{})
        indexes=groups.get(key,[])
        if not indexes:return
        self._active_primary_workspace=key
        self.constellation_toolbar.setVisible(key=="constellation")
        for group_indexes in groups.values():
            for index in group_indexes:
                if index < len(self.view_tabs._buttons):self.view_tabs._buttons[index].setVisible(index in indexes)
        target=indexes[min(max(0,index_in_group),len(indexes)-1)]
        self.view_tabs.setCurrentIndex(target)
        if key in self._secondary_workspace_buttons and self._secondary_workspace_buttons[key]:
            self._secondary_workspace_buttons[key][min(max(0,index_in_group),len(self._secondary_workspace_buttons[key])-1)].setChecked(True)
        self.project_drawer.hide();self.project_panel.setProperty("drawerExpanded",False)
        self._set_secondary_navigation(expand_navigation)
        self.workspace_context_nav.setVisible(key=="constellation" and target==getattr(self,"_result_workspace_index",-1))
        for pos,button in enumerate(self.project_buttons):button.setChecked((key==("calculation","simulation","constellation")[pos]))
        self.project_drawer.hide();self.project_panel.setProperty("drawerExpanded",False);self._enforce_splitter_layout()
        self.view_tabs._position_overlay_navigation()

    def _open_channel_model(self,model):
        index=self._workspace_groups["simulation"][0]
        channel=self.view_tabs._stack.widget(index)
        channel.open_model(model)
        self._switch_primary_workspace("simulation",0,True)

    def _central_workspace_changed(self,index):
        self.constellation_toolbar.setVisible(index in self._workspace_groups.get("constellation",[]))
        if index in getattr(self,"_property_workspace_indexes",[])[:5]:self._refresh_parameter_actions()
        is_planning=index==getattr(self,"_result_workspace_index",-1)
        self.workspace_context_nav.setCurrentIndex(0);self.workspace_context_nav.setVisible(is_planning);self.view_tabs._position_overlay_navigation()
        if is_planning:
            self._planning_subtab_changed(self.planning_tabs.currentIndex())
        else:
            self._sync_worker_display_options()

    def _planning_subtab_changed(self,index):
        if index==0:
            self.planning_map_layout.addWidget(self.map_workspace)
            if self.web_ready:self.web.page().runJavaScript("setViewPage('planning')")
            for delay in (0,100,300):QTimer.singleShot(delay,self._refresh_cesium_view)
        elif index==1 and self.planning_results.latest_data:
            self.planning_results._render()
        elif index==2 and self.planning_resources.latest_data:
            self.planning_resources._refresh_handover_actual(self.planning_resources.latest_data)
            self.planning_resources._render(True,False)
        elif index==3 and self.planning_evaluation.latest_data:
            self.planning_evaluation._render(True,False)
        elif index==4:
            self.input_map_layout.addWidget(self.map_workspace)
            if self.web_ready:self.web.page().runJavaScript(f"setViewPage('{self.input_view_mode}')")
            for delay in (0,100,300):QTimer.singleShot(delay,self._refresh_cesium_view)
        self._sync_worker_display_options()

    def _refresh_rain_view(self):
        try:
            stations=(self.active_config.stations if self.active_config else self._stations())
            self.rain_forecast_view.set_scenario(stations,self.duration.value(),
                (self.prepared_metadata or {}).get("epoch") or self._simulation_start_utc())
        except (ValueError,TypeError,AttributeError):
            self.rain_forecast_view.set_scenario([],self.duration.value())

    def _sync_result_gateway_scope(self,source):
        if self._syncing_gateway_scope:return
        self._syncing_gateway_scope=True
        try:
            gateway=source.currentData();self.selected_result_gateway=gateway
            for selector in (self.planning_results.gateway_scope,self.planning_resources.gateway_scope,self.planning_evaluation.gateway_scope):
                if selector is source:continue
                index=selector.findData(gateway)
                if index>=0 and index!=selector.currentIndex():selector.setCurrentIndex(index)
        finally:self._syncing_gateway_scope=False

    @Slot(str)
    def _input_view_changed(self,mode):
        if mode not in ("topology","business") or mode==self.input_view_mode:return
        self.input_view_mode=mode;self._sync_worker_display_options()

    def _project_item_selected(self,item,_column):
        tab_index=item.data(0,Qt.ItemDataRole.UserRole)
        if tab_index==4:
            self._show_property_section(4)
            return
        if isinstance(tab_index,int):
            self._show_property_section(tab_index); self.property_title.setText(f"属性面板 · {item.text(0)}")

    def _show_property_section(self,index):
        self._active_property_index=index
        if hasattr(self,"_property_workspace_indexes") and 0<=index<len(self._property_workspace_indexes):
            target=self._property_workspace_indexes[index]
            local_index=self._workspace_groups["constellation"].index(target)
            self._switch_primary_workspace("constellation",local_index)
            if index<5:
                self.base_tabs.setCurrentIndex(index)
                self.base_stack.setCurrentIndex(index)

    def _select_project_drawer(self,index):
        if not self._drawer_expanded(self.project_panel):
            self._active_project_index=index; self._focus_project_target(); self._set_project_drawer(True)
        elif self._active_project_index == index:
            self._set_project_drawer(False)
        else:
            self._active_project_index=index; self._focus_project_target(); self._update_project_buttons(True)

    def _focus_project_target(self):
        target=self._project_targets[self._active_project_index]; self.project_tree.setCurrentItem(target); target.setExpanded(True)
        parent=target.parent()
        while parent is not None:parent.setExpanded(True); parent=parent.parent()

    def _update_project_buttons(self,expanded):
        for key,button in zip(("calculation","simulation","constellation"),self.project_buttons):
            button.setChecked(key==getattr(self,"_active_primary_workspace",None))

    def _set_project_drawer(self,expanded):
        if expanded:self._focus_project_target()
        self._animate_side_drawer(self.project_panel,expanded,300,self.left_panel_action); self._update_project_buttons(expanded)

    def _select_property_drawer(self,index):
        self._show_property_section(index)

    def _update_property_buttons(self,expanded):
        for i,button in enumerate(self.property_buttons):button.setChecked(expanded and i==self._active_property_index)

    def _set_property_drawer(self,expanded):
        self.property_panel.setProperty("drawerExpanded",False);self.property_drawer.hide();self.property_panel.hide();self.property_panel.setFixedWidth(0)
        self._enforce_splitter_layout()

    def _drawer_expanded(self,panel):
        return bool(panel.property("drawerExpanded"))

    def _animate_side_drawer(self,panel,expanded,full_width,action):
        drawer=self.project_drawer if panel is self.project_panel else self.property_drawer
        panel.setProperty("drawerExpanded",expanded)
        if expanded:
            drawer.show(); panel.setFixedWidth(full_width)
        else:
            drawer.hide()
        if action is not None:action.setChecked(expanded)
        self._enforce_splitter_layout()

    def _enforce_splitter_layout(self):
        if not hasattr(self,"main_splitter"):return
        left=300 if self._drawer_expanded(self.project_panel) else max(48,self.project_rail.width())
        right=0
        self.project_panel.setFixedWidth(left); self.property_panel.setFixedWidth(right)
        available=max(240,self.main_splitter.width()-left-right-self.main_splitter.handleWidth()*2)
        self.main_splitter.setSizes([left,available,right])
        if hasattr(self,"web") and self.web_ready:
            QTimer.singleShot(0,self._refresh_cesium_view)

    def _set_scenario_editable(self,editable):
        for widget in self.scenario_edit_widgets:widget.setEnabled(editable)
        if hasattr(self,"rain_forecast_view"):self.rain_forecast_view.set_input_enabled(editable)
        if editable:
            self.eccentricity.setEnabled(self.orbit_shape.currentIndex()!=0)
            self._walker_mode_changed(self.walker_mode.currentIndex())
            self._gateway_mode_changed(self.gateway_planning_mode.currentIndex())
        self.property_title.setText("场景参数" if editable else "场景参数 · 仿真期间已锁定")

    def _refresh_scene_preview(self,_value=None):
        if not hasattr(self,"scene_tree"):return
        source="Walker参数" if self.source.currentIndex()==0 else "TLE文件"
        shell_text=f"{self.shell_count.value()}壳层" if self.source.currentIndex()==0 and self.walker_mode.currentIndex()==0 else "单壳层"
        self._set_tree_children(self.scene_tree,[f"轨道来源：{source}",f"Walker方案：{shell_text}",f"卫星：{self.sat_count.value():,} 颗",f"轨道面：{self.planes.value()} 个",f"仿真时长：{self.duration.value():g} s",f"步进：{self.step.value():g} s"])
        stations=[]
        for row in range(self.station_table.rowCount()):
            name=self.station_table.item(row,0); lat=self.station_table.item(row,1); lon=self.station_table.item(row,2)
            if name and lat and lon:stations.append(f"{row+1}. {name.text()}（{lat.text()}°, {lon.text()}°）")
        self._set_tree_children(self.gateway_tree,stations)
        for i in range(self.gateway_tree.childCount()):self.gateway_tree.child(i).setData(0,Qt.ItemDataRole.UserRole,2)
        self.scene_info.setText(f"场景配置预览\n{self.sat_count.value():,}颗卫星 / {self.planes.value()}轨道面\n{len(stations)}个信关站 / {self.duration.value():g}秒")
        self.project_root.setExpanded(True); self.network_layer_tree.setExpanded(True); self.network_scenes_tree.setExpanded(True); self.current_scene_node.setExpanded(True)
        self._refresh_parameter_actions()

    def _refresh_parameter_actions(self,*_values):
        if not getattr(self,"base_parameter_status",None):return
        try:self._config();error=""
        except Exception as exc:error=str(exc)
        if error:
            message=f"● 参数需要完善：{error}"
            color,border,background="#eebfc4","#9d6570","#30252e"
        elif self.worker is not None:
            message="● 基础数据已准备或任务正在运行。需要修改参数时，请先结束当前任务。"
            color,border,background="#d9d3b8","#807b62","#2c2d2b"
        else:
            message="● 基础参数可用：星座、星间链路、信关站、业务和雨衰参数将一起生成基础数据。下一步：点击顶部工具栏的「生成基础数据」。"
            color,border,background="#b9dce8","#367b94","#102c3c"
        for label in self.base_parameter_status:
            label.setText(message)
            label.setStyleSheet(f"QLabel{{color:{color};background:{background};border:1px solid {border};border-radius:5px;padding:8px 12px;font-size:14px;font-weight:700;}}")

    @staticmethod
    def _set_tree_children(parent, labels):
        while parent.childCount(): parent.removeChild(parent.child(0))
        for label in labels: QTreeWidgetItem(parent,[label])

    def _append_priority_region(self,name,lat,lon,radius_km):
        if self.priority_region_table.rowCount()>=2:return
        row=self.priority_region_table.rowCount();self.priority_region_table.insertRow(row)
        for column,value in enumerate((name,lat,lon,radius_km)):self.priority_region_table.setItem(row,column,QTableWidgetItem(str(value)))
        if hasattr(self,"add_priority_region_btn"):self.add_priority_region_btn.setEnabled(self.priority_region_table.rowCount()<2)
        self._preview_priority_regions()

    def _remove_priority_region(self):
        row=self.priority_region_table.currentRow()
        if row>=0:self.priority_region_table.removeRow(row)
        self.add_priority_region_btn.setEnabled(self.priority_region_table.rowCount()<2)
        self._preview_priority_regions()

    def _preview_priority_regions(self,*_args):
        if not getattr(self,"web_ready",False):return
        try:regions=self._priority_regions()
        except ValueError:return
        self.web.page().runJavaScript(f"setPriorityRegions({json.dumps(regions,ensure_ascii=False)})")

    def _priority_regions(self):
        result=[]
        for row in range(self.priority_region_table.rowCount()):
            try:
                name=self.priority_region_table.item(row,0).text().strip() or f"重点区域{row+1}"
                lat=float(self.priority_region_table.item(row,1).text());lon=float(self.priority_region_table.item(row,2).text());radius=float(self.priority_region_table.item(row,3).text())
                if not -90<=lat<=90 or not -180<=lon<=180 or radius<=0:raise ValueError
                result.append({"name":name,"lat":lat,"lon":lon,"radius_km":radius})
            except (AttributeError,ValueError):raise ValueError(f"重点任务区域第{row+1}行参数无效")
        return result

    def _append_station(self,name,lat,lon,alt=0,antenna_count=20,channel_count=None):
        row=self.station_table.rowCount(); self.station_table.insertRow(row)
        channel_count=antenna_count if channel_count is None else channel_count
        for col,value in enumerate((name,lat,lon,alt,antenna_count,channel_count)):
            item=QTableWidgetItem(str(value))
            self.station_table.setItem(row,col,item)
    def _station_item_changed(self,item):
        if item.column() in (4,5):
            try:value=max(1,int(float(item.text())))
            except ValueError:value=1
            self.station_table.blockSignals(True)
            item.setText(str(value))
            other_col=5 if item.column()==4 else 4
            other=self.station_table.item(item.row(),other_col)
            if other is not None:
                try:other_value=max(1,int(float(other.text())))
                except ValueError:other_value=1
                if item.column()==4 and other_value>value:other.setText(str(value))
                if item.column()==5 and other_value<value:other.setText(str(value))
            self.station_table.blockSignals(False)
            self._ensure_standby_planning()
        self._refresh_scene_preview()
    def _ensure_standby_planning(self):
        for row in range(self.station_table.rowCount()):
            antenna=self.station_table.item(row,4);channel=self.station_table.item(row,5)
            if antenna is None or channel is None:continue
            try:has_spare=int(float(antenna.text()))>int(float(channel.text()))
            except ValueError:continue
            if has_spare:
                index=self.planning_strategy.findData("slot_tracking")
                if index>=0 and self.planning_strategy.currentIndex()!=index:self.planning_strategy.setCurrentIndex(index)
                return
    def _add_preset_station(self):
        name=self.station_preset.currentText(); self._append_station(name,*PRESET_STATIONS[name],alt=PRESET_STATION_ALTITUDES_M.get(name,0.)); self._refresh_scene_preview()
    def _remove_station(self):
        rows=sorted({x.row() for x in self.station_table.selectedIndexes()},reverse=True)
        for row in rows:self.station_table.removeRow(row)
        self._refresh_scene_preview()
    def _orbit_shape_changed(self, index):
        circular = index == 0
        if circular:
            self.eccentricity.setValue(0.0000001)
        self.eccentricity.setEnabled(not circular)
    def _orbit_latitude_ceiling(self):
        if self.walker_mode.currentIndex()==0:
            inclinations=[float(shell["inclination_deg"]) for shell in self._walker_shells()]
        else:
            inclinations=[float(self.inclination.value())]
        return min(90.,max((min(value,180.-value) for value in inclinations),default=90.))
    def _latitude_limit_changed(self,_value):
        if not getattr(self,"_setting_lat_limit",False):self._lat_limit_auto=False
    def _sync_default_latitude_limit(self,*_args):
        if not hasattr(self,"lat_limit") or not getattr(self,"_lat_limit_auto",False):return
        try:ceiling=self._orbit_latitude_ceiling()
        except (ValueError,AttributeError):return
        self._setting_lat_limit=True
        try:self.lat_limit.setValue(ceiling)
        finally:self._setting_lat_limit=False
    def _walker_shells(self):
        shells=[]
        for row in range(self.shell_table.rowCount()):
            try:
                name=self.shell_table.item(row,0).text().strip() or f"L{row+1}"
                altitude=float(self.shell_table.item(row,1).text())
                inclination=float(self.shell_table.item(row,2).text())
                planes=int(self.shell_table.item(row,3).text())
                per_plane=int(self.shell_table.item(row,4).text())
            except (AttributeError,ValueError):
                raise ValueError(f"壳层参数表第{row+1}行包含无效参数")
            if altitude<100 or not 0<=inclination<=180 or planes<1 or per_plane<1:
                raise ValueError(f"壳层参数表第{row+1}行参数超出有效范围")
            shells.append({"name":name,"altitude_km":altitude,"inclination_deg":inclination,
                           "planes":planes,"per_plane":per_plane,"satellite_count":planes*per_plane})
        return shells
    def _walker_mode_changed(self,index):
        multi=index==0
        self.shell_count.setVisible(multi);self.shell_table.setVisible(multi)
        for widget in (self.sat_count,self.planes,self.altitude,self.inclination):widget.setEnabled(not multi)
        self._walker_shells_changed();self._sync_default_latitude_limit()
    def _shell_count_changed(self,count):
        old=self.shell_table.rowCount();self.shell_table.blockSignals(True);self.shell_table.setRowCount(count)
        defaults=((508,53,80,100),(508,70,60,100),(508,90,40,100),(508,30,20,100))
        for row in range(old,count):
            altitude,inclination,planes,per_plane=defaults[row] if row<len(defaults) else (508,min(98,30+10*row),20,100)
            for col,value in enumerate((f"L{row+1}",altitude,inclination,planes,per_plane)):
                item=QTableWidgetItem(str(value));item.setFlags(item.flags() if col else item.flags() & ~Qt.ItemFlag.ItemIsEditable);self.shell_table.setItem(row,col,item)
        for row in range(count):
            if self.shell_table.item(row,0):self.shell_table.item(row,0).setText(f"L{row+1}")
        self.shell_table.blockSignals(False);self._walker_shells_changed()
    def _walker_shells_changed(self,_item=None):
        if not hasattr(self,"walker_mode") or self.walker_mode.currentIndex()!=0:return
        try:
            shells=self._walker_shells();total=sum(x["satellite_count"] for x in shells);planes=sum(x["planes"] for x in shells)
        except ValueError:return
        self.sat_count.setValue(total);self.planes.setValue(planes);self.center_plane.setMaximum(planes) if hasattr(self,"center_plane") else None
        if hasattr(self,"station_table"):self._refresh_scene_preview()
        self._sync_default_latitude_limit()
    def _browse_tle(self):
        path,_=QFileDialog.getOpenFileName(self,"选择TLE文件",str(ROOT),"TLE文件 (*.txt *.tle);;所有文件 (*)")
        if path:self.tle_path.setText(path)
    def _browse_traffic_grid(self):
        path,_=QFileDialog.getOpenFileName(self,"选择业务网格CSV",str(ROOT),"业务网格 (*.csv);;所有文件 (*)")
        if path:self.traffic_grid_path.setText(path)
    def _browse_modcod_table(self):
        path,_=QFileDialog.getOpenFileName(self,"选择SNR—速率表",str(ROOT),"CSV表格 (*.csv);;所有文件 (*)")
        if path:self.modcod_table_path.setText(path)
    def _web_loaded(self,ok):
        self.web_ready=ok;self.status.setText("Cesium视图就绪" if ok else "Cesium页面加载失败")
        if ok:
            QTimer.singleShot(0,lambda:self._planning_subtab_changed(self.planning_tabs.currentIndex()))
            QTimer.singleShot(0,self._preview_priority_regions)
    def _stations(self):
        result=[]
        forecast=self.rain_source.currentIndex()==1
        grades=self.rain_forecast_view.selected_grades()
        for row in range(self.station_table.rowCount()):
            name=self.station_table.item(row,0).text()
            grade=grades.get(name,"中雨" if forecast else "轻雨")
            station={"name":name,"lat":float(self.station_table.item(row,1).text()),"lon":float(self.station_table.item(row,2).text()),"alt":float(self.station_table.item(row,3).text()),"antenna_count":int(float(self.station_table.item(row,4).text())),"channel_count":int(float(self.station_table.item(row,5).text())),"frequency_ghz":self.feeder_frequency.value(),"rain_grade":grade}
            if forecast:station["forecast_rain_scale"]={"轻雨":.8,"中雨":1.,"重雨":1.2}[grade]
            result.append(station)
        return result
    def _gateway_mode_changed(self,index):
        for widget in (self.station_preset,self.add_station_btn,self.station_table,self.remove_station_btn):widget.setEnabled(True)
        self.gateway_planning_enabled.setChecked(False)
    def _update_gsl_distance_hint(self,*_args):
        if not hasattr(self,"gsl_distance_hint"):return
        radius_km=EARTH_RADIUS_M/1000.;altitude_km=max(0.,self.altitude.value());elevation=math.radians(self.elevation.value())
        slant=math.sqrt(max(0.,(radius_km+altitude_km)**2-(radius_km*math.cos(elevation))**2))-radius_km*math.sin(elevation)
        text=f"按主壳层高度 {altitude_km:g} km 计算，最低仰角处参考斜距约 {slant:.1f} km。实际可见性按每颗卫星的位置和高度计算。"
        text+=" 不再使用手工斜距上限。"
        self.gsl_distance_hint.setText(text)

    def _simulation_start_utc(self):
        local=self.simulation_start.dateTime().toPython().replace(tzinfo=None)
        return local.replace(tzinfo=timezone(timedelta(hours=8))).astimezone(timezone.utc).isoformat()

    def _set_start_from_monthly_rain(self,instant):
        beijing=instant.astimezone(timezone(timedelta(hours=8)))
        self.simulation_start.setDateTime(QDateTime.fromString(beijing.strftime("%Y-%m-%d %H:%M"),"yyyy-MM-dd HH:mm"))

    def _refresh_rain_start_time(self):
        view=self.rain_forecast_view
        view.epoch_iso=self._simulation_start_utc()
        snapshot=view.forecast_snapshot or {}
        if snapshot and datetime.fromisoformat(snapshot.get("start_iso","2000-01-01T00:00:00+00:00"))!=datetime.fromisoformat(view.epoch_iso):
            view.forecast_snapshot=None
            view._clear("仿真起点已改变，请重新获取天气预报")
        view._update_time_context()
        if view.source.currentIndex()==0:view.refresh()

    def _rain_source_changed(self,index):
        view=self.rain_forecast_view
        view.history_mode=False
        view.source.setCurrentIndex(1 if index==1 else 0)
        view.station_grade_panel.setVisible(True)
        view.set_scenario(view.stations,self.duration.value(),view.epoch_iso)
        view._source_changed()
        snapshot=view.forecast_snapshot or {}
        if index==1 and snapshot.get("source") not in ("Open-Meteo hourly forecast","imported weather forecast CSV"):
            view._clear("")

    def _forecast_loaded(self,snapshot):
        self.rain_source.setCurrentIndex(1)
        self.rain_forecast_view.forecast_snapshot=snapshot
        self.rain_forecast_view._render_snapshot()

    def _config(self):
        self._ensure_standby_planning()
        source="walker" if self.source.currentIndex()==0 else "tle"; tle=self.tle_path.text().strip()
        if source=="tle" and not Path(tle).is_file(): raise ValueError("请选择有效的TLE文件")
        speed=float(self.speed.currentText().replace("×",""))
        eccentricity = 0.0000001 if self.orbit_shape.currentIndex() == 0 else self.eccentricity.value()
        display_count = (3, 5, 0)[self.display_planes.currentIndex()]
        isl_pattern = "4isl_grid" if self.isl_pattern.currentIndex() == 0 else "3isl_brick"
        walker_layout = "delta" if self.walker_layout.currentIndex() == 0 else "star"
        seam_enabled = source == "walker" and walker_layout == "star"
        walker_mode="multi_shell" if self.walker_mode.currentIndex()==0 else "single"
        walker_shells=self._walker_shells() if source=="walker" and walker_mode=="multi_shell" else []
        satellite_count=sum(x["satellite_count"] for x in walker_shells) if walker_shells else self.sat_count.value()
        plane_count=sum(x["planes"] for x in walker_shells) if walker_shells else self.planes.value()
        seam_after_plane = plane_count-1
        traffic_path=self.traffic_grid_path.text().strip()
        if traffic_path and not Path(traffic_path).is_file(): raise ValueError("请选择有效的业务网格CSV文件")
        modcod_path=self.modcod_table_path.text().strip()
        if modcod_path and not Path(modcod_path).is_file(): raise ValueError("请选择有效的SNR—速率CSV文件")
        rain_sources=("geographic_auto","weather_forecast");rain_sigmas=(0.50,0.35,0.20,0.12)
        stations=self._stations()
        for station in stations:station["simulation_start_utc"]=self._simulation_start_utc()
        gateway_mode="specified"
        if not stations:raise ValueError("请至少手动添加一个信关站")
        forecast_data={}
        if self.rain_enabled.isChecked() and self.rain_source.currentIndex()==1:
            saved=self.rain_forecast_view.forecast_snapshot or {}
            if saved.get("source") not in ("Open-Meteo hourly forecast","imported weather forecast CSV"):
                raise ValueError("请在多站点雨衰页获取或导入天气预报。")
            if datetime.fromisoformat(saved.get("start_iso","2000-01-01T00:00:00+00:00"))!=datetime.fromisoformat(self._simulation_start_utc()):
                raise ValueError("天气预报起点与仿真起始时间不一致。")
            install_station_forecast(stations,saved,self.duration.value())
            forecast_data=saved
        if self.planning_horizon.value()<self.planning_period.value():raise ValueError("规划预测窗口不能短于滚动规划周期")
        if self.planning_slot.value()>self.planning_horizon.value():raise ValueError("规划时间片不能大于规划预测窗口")
        if self.fast_adjust_period.value()<self.fast_evaluation_period.value():raise ValueError("快环调整间隔不能短于状态评估周期")
        capacity_weight=self.planning_capacity_weight.value()/100.0 if self.planning_strategy.currentData() in ("window_margin","slot_tracking") else 0.0
        delay_weight=1.0-capacity_weight if self.planning_strategy.currentData() in ("window_margin","slot_tracking") else 0.0
        if self.feeder_link_mode.currentData()=="dual" and min(self.satellite_antennas.value(),self.satellite_channels.value())<2:
            raise ValueError("单星双馈电链路需要至少2副卫星天线和2个卫星通道")
        config=SimulationConfig(source,tle,satellite_count,plane_count,walker_layout,self.altitude.value(),self.inclination.value(),eccentricity,self.arg_perigee.value(),self.duration.value(),self.step.value(),speed,self.lat_limit.value(),self.elevation.value(),0.0,self.max_isl.value(),isl_pattern,seam_enabled,seam_after_plane,stations,self.center_plane.value()-1,display_count,self.show_sat.isChecked(),self.show_same.isChecked(),self.show_cross.isChecked(),self.show_gsl.isChecked(),self.show_motion.isChecked(),self.show_labels.isChecked(),self.traffic_enabled.isChecked(),traffic_path,self.traffic_dense_percentile.value(),self.traffic_dense_max_satellites.value(),self.traffic_random_sigma.value(),self.traffic_outside_china_percent.value(),self.traffic_total_gbps.value(),self.traffic_cluster_radius.value(),self.planning_enabled.isChecked(),self.planning_period.value(),self.feeder_bandwidth.value(),self.snr_margin.value(),modcod_path,85.0,self.switching_loss.value(),self.rain_enabled.isChecked(),rain_sources[self.rain_source.currentIndex()],rain_sigmas[self.rain_sense.currentIndex()],self.rain_forecast.value(),self.rain_p90.isChecked(),self.satellite_antennas.value(),self.satellite_channels.value(),self.satellite_channel_capacity.value(),self.geo_interference.isChecked(),self.gateway_eirp.value(),self.gateway_gt.value(),self.gateway_array_loss.value(),walker_mode,walker_shells,"","",self.gateway_planning_enabled.isChecked(),5,self.gateway_max_sites.value(),self.gateway_redundancy.value(),self.gateway_max_antennas.value(),gateway_mode,self.planning_horizon.value(),self.planning_slot.value(),self.fast_evaluation_period.value(),self.fast_adjust_period.value(),self.route_update_period.value(),30.0,self.traffic_landing_percent.value(),self.geo_satellite_count.value(),self.geo_center_longitude.value(),self.geo_longitude_spacing.value(),self.geo_altitude.value(),self.gso_i_over_n.value(),self.gso_protection_angle.value(),self.planning_capacity_reserve.value(),self._priority_regions(),capacity_weight,delay_weight,self.feeder_frequency.value(),self.feeder_rolloff.value(),self.satellite_eirp.value(),self.planning_strategy.currentData(),forecast_data,self._simulation_start_utc())
        config.feeder_link_mode=self.feeder_link_mode.currentData()
        return config
    @Slot()
    def _apply_scheduling_parameters(self):
        if self.fast_adjust_period.value()<self.fast_evaluation_period.value():
            QMessageBox.warning(self,"调度参数","最短调整间隔不能短于状态评估周期。")
            return
        if self.worker is not None:
            self.worker.set_scheduling_parameters(self.fast_evaluation_period.value(),self.fast_adjust_period.value(),self.route_update_period.value(),30.0,85.0/100.0,self.switching_loss.value()/100.0)
            self.status.setText("调度参数已应用，从下一仿真帧生效；不会重新执行离线规划")
        else:self.status.setText("调度参数已保存，开始仿真后生效")

    @Slot()
    def _run_all_stages(self):
        """Run preparation, offline planning and simulation as one workflow."""
        if self.loaded_result:
            QMessageBox.information(self,"一键运行","请先关闭当前仿真结果回放。")
            return
        if self.worker is not None and self.prepared_ready and self.is_paused and self._simulation_at_end():
            self.stop_simulation()
            self._run_all_after_stop=True
            return
        if self.worker is not None and not (self.prepared_ready and self.is_paused and self.current_full_frame is None):
            QMessageBox.information(self,"一键运行","当前任务正在运行，请结束后再执行一键运行。")
            return
        if self._station_rain_settings_stale():
            self.stop_simulation()
            self._run_all_after_stop=True
            return
        if not self.web_ready:
            QMessageBox.warning(self,"视图未就绪","请等待三维地图加载完成。")
            return
        try:cfg=self._config()
        except Exception as exc:
            QMessageBox.warning(self,"参数错误",str(exc));return
        if abs(float(cfg.duration_s)-600.0)>1e-9:
            QMessageBox.warning(self,"仿真时长","离线规划固定覆盖10分钟，请将仿真时长设置为600秒。")
            return
        self._one_click_running=True;self.run_all_btn.setText("一键运行中…");self._sync_run_controls()
        if self.worker is None:
            self.status.setText("一键运行：生成或加载轨道与业务基础数据；随后自动进入离线规划")
            self.start_simulation()
        else:
            self.status.setText("一键运行：生成或加载离线规划方案；随后自动开始仿真")
            QTimer.singleShot(0,self._run_offline_planning)

    def _reset_one_click_run(self):
        self._one_click_running=False
        if hasattr(self,"run_all_btn"):
            self.run_all_btn.setText("一键运行")
            self._sync_run_controls()

    def _simulation_at_end(self):
        for frame in (self.latest_full_frame,self.current_full_frame):
            if frame and int(frame.get("total",0))>0 and int(frame.get("index",-1))>=int(frame["total"])-1:
                return True
        return False

    def _station_rain_settings_stale(self):
        if self.worker is None or self.active_config is None:return False
        selected=self.rain_forecast_view.selected_grades()
        default="中雨" if self.rain_source.currentIndex()==1 else "轻雨"
        return any((station.get("rain_grade") or default)!=(selected.get(station.get("name"),default) or default)
                   for station in self.active_config.stations)

    def _sync_run_controls(self):
        """Keep workflow actions consistent with the worker and planning state."""
        if not hasattr(self,"run_all_btn"):return
        if self.loaded_result:
            self.run_all_btn.setEnabled(False);self.prepare_btn.setEnabled(False);self.offline_plan_btn.setEnabled(False)
            self.pause_btn.setText("暂停" if self.result_playing else "继续")
            self.pause_btn.setEnabled(bool(self.loaded_frame_indices));self.stop_btn.setEnabled(True)
            return
        active=self.worker is not None
        ready=active and self.prepared_ready and self.is_paused
        planning=self.offline_planning_started_at is not None
        busy=self.user_stopping or self.regenerate_pending or planning
        idle=not active and self.thread is None
        initial=ready and self.current_full_frame is None
        completed=ready and self._simulation_at_end()
        self.run_all_btn.setEnabled(not self._one_click_running and not busy and (idle or initial or completed))
        self.prepare_btn.setEnabled(not self._one_click_running and not busy and (idle or initial))
        self.offline_plan_btn.setEnabled(not self._one_click_running and not busy and ready)
        self.start_btn.setEnabled(not busy and ready and self.offline_rain_grade.currentData() is not None)
        self.pause_btn.setText("继续" if self.is_paused else "暂停")
        self.pause_btn.setEnabled(not busy and active and self.prepared_ready and
                                  (not self.is_paused or self.current_full_frame is not None))
        self.stop_btn.setEnabled(active and not self.user_stopping)

    def _refresh_antenna_switch_controls(self):
        mechanical=self.antenna_steering_type.currentData()=="mechanical"
        for widget in (self.antenna_az_speed,self.antenna_el_speed,self.antenna_az_accel,self.antenna_el_accel,self.antenna_acquisition):widget.setEnabled(mechanical)
        self.antenna_electronic_latency.setEnabled(not mechanical)
        self.antenna_electronic_scan.setEnabled(not mechanical)
        self.max_slot_pointing_change.setEnabled(self.pointing_limit_mode.currentData()=="angle")

    @Slot()
    def _run_offline_planning(self):
        if self.worker is None or not self.prepared_ready:
            QMessageBox.information(self,"离线规划","请先生成10分钟场景的基础数据。")
            return
        if self._station_rain_settings_stale():
            QMessageBox.information(self,"站点雨衰档位已改变","请重新点击“生成基础数据”，再生成离线规划方案。其他未变化的基础模型会复用缓存。")
            self._reset_one_click_run()
            return
        selected_source=("geographic_auto","weather_forecast")[self.rain_source.currentIndex()]
        if self.active_config and selected_source!=self.active_config.rain_source:
            QMessageBox.information(self,"雨场参数已改变","雨场来源已改变。请重新点击“生成基础数据”；轨道、星间链路和业务缓存会按各自参数复用。")
            return
        if selected_source=="weather_forecast" and self.active_config and self.rain_forecast_view.forecast_snapshot!=self.active_config.weather_forecast:
            QMessageBox.information(self,"历史降水数据已更新","请重新点击“生成基础数据”，再生成离线规划方案。")
            return
        self.offline_plan_btn.setEnabled(False);self.start_btn.setEnabled(False);self.offline_rain_grade.setEnabled(False)
        self.state_badge.setText("● 离线规划中");self.status.setText("正在生成或加载离线规划方案…")
        self.offline_planning_started_at=time.perf_counter();self.busy_overlay.start("正在检查规划参数与基础数据缓存…")
        self._sync_run_controls()
        strategy=self.planning_strategy.currentData()
        capacity=self.planning_capacity_weight.value()/100.0 if strategy in ("window_margin","slot_tracking") else 0.0
        delay=1.0-capacity if strategy in ("window_margin","slot_tracking") else 0.0
        if self.active_config is not None:
            self.active_config.planning_capacity_weight=capacity
            self.active_config.planning_delay_weight=delay
            self.active_config.planning_capacity_reserve_percent=self.planning_capacity_reserve.value()
            self.active_config.planning_selection_strategy=strategy
            self.active_config.feeder_link_mode=self.feeder_link_mode.currentData()
        steering=(self.antenna_steering_type.currentData(),self.antenna_az_speed.value(),self.antenna_el_speed.value(),
                  self.antenna_acquisition.value(),self.antenna_electronic_latency.value(),self.antenna_switch_window.value(),
                  self.antenna_electronic_scan.value(),self.antenna_az_accel.value(),self.antenna_el_accel.value())
        angle_limit=self.max_slot_pointing_change.value() if self.pointing_limit_mode.currentData()=="angle" else 0.
        self.worker.request_offline_planning(capacity,delay,self.planning_capacity_reserve.value()/100.0,strategy,angle_limit,steering,self.feeder_link_mode.currentData())

    def _populate_planning_choices(self,catalog):
        previous=self.offline_rain_grade.currentData() or "站点配置"
        groups={grade:[row for row in catalog if row.get("rain_grade")==grade]
                for grade in dict.fromkeys(row.get("rain_grade") for row in catalog)}
        self.offline_rain_grade.blockSignals(True);self.offline_rain_grade.clear()
        for grade,plans in groups.items():
            if len(plans)!=2:continue
            strategy={"window_margin":"容量时延加权","slot_tracking":"五分钟连续规划·联网预报" if plans[0].get("rain_field")=="forecast" else "五分钟连续规划·空间雨强场"}.get(plans[0].get("selection_strategy"),"容量可行优先时延")
            index=self.offline_rain_grade.count();self.offline_rain_grade.addItem(f"{_rain_severity_text(grade)} · 2个时段 · {strategy}",grade)
            self.offline_rain_grade.setItemData(index,f"本次规划批次：{str(plans[0].get('planning_spec_hash','--'))[:12]}",Qt.ItemDataRole.ToolTipRole)
        if not self.offline_rain_grade.count():self.offline_rain_grade.addItem("尚无完整可执行的规划方案",None)
        index=self.offline_rain_grade.findData(previous)
        if index<0:index=self.offline_rain_grade.findData("站点配置")
        if index<0:index=0
        self.offline_rain_grade.setCurrentIndex(max(0,index));self.offline_rain_grade.setEnabled(self.offline_rain_grade.currentData() is not None)
        self.offline_rain_grade.blockSignals(False)

    @Slot(list)
    def _offline_planning_ready(self,catalog):
        if self.worker and self.worker.audit_directory:
            self.planning_results.pointing_summary.setToolTip("天线指向核查文件："+self.worker.audit_directory)
        if self.user_stopping:return
        self.busy_overlay.stop();self.offline_planning_started_at=None
        self.planning_results.station_names=[station["name"] for station in self.active_config.stations] if self.active_config else []
        _sync_gateway_scope(self.planning_results.gateway_scope,self.planning_results.station_names)
        self.planning_results.set_offline_catalog(catalog);self.planning_results.result_tabs.setCurrentIndex(0);self.planning_tabs.setCurrentIndex(1);self.offline_plan_btn.setEnabled(True)
        self._populate_planning_choices(catalog)
        if self.offline_rain_grade.currentData() is None:
            self._reset_one_click_run()
            self.start_btn.setEnabled(False);self.state_badge.setText("● 离线规划失败");self.status.setText("离线规划未生成任何方案，请检查规划日志后重试")
            QMessageBox.critical(self,"离线规划失败","没有生成可执行的离线方案，仿真无法启动。")
            return
        infeasible=[row for row in catalog if not row.get("slot_delivery_target_satisfied",row.get("delivery_target_satisfied",False))]
        # An infeasible plan is still a valid simulation input: running it is
        # how users inspect the shortfall and scheduling behaviour.  Only an
        # empty catalog blocks simulation.
        self.start_btn.setEnabled(True)
        if infeasible:
            worst=max(infeasible,key=lambda row:float(row.get("delivery_gap_gbps",0)))
            self.state_badge.setText("● 离线方案有容量缺口")
            self.status.setText(f"离线规划已生成，可开始仿真；{len(infeasible)}/{len(catalog)} 个方案未达到99%，最大缺口 {float(worst.get('delivery_gap_gbps',0)):.3f} Gb/s，详见“规划方案→规划批次”")
            if not self._one_click_running:
                QMessageBox.warning(self,"离线规划完成但存在缺口",f"已生成 {len(catalog)} 个方案，可以开始仿真。\n\n其中 {len(infeasible)} 个方案未达到99%计划送达目标，最大缺口 {float(worst.get('delivery_gap_gbps',0)):.3f} Gb/s。\n已自动打开“规划批次”，可查看每个时段和雨衰工况的容量校核。")
        else:
            self.state_badge.setText("● 离线方案就绪");self.status.setText(f"{len(catalog)}个方案均达到99%送达目标；已选择 {self.offline_rain_grade.currentText()}")
        self.worker.set_offline_rain_grade(self.offline_rain_grade.currentData())
        self._sync_run_controls()
        if self._one_click_running:
            self.status.setText(f"一键运行：开始仿真，执行 {self.offline_rain_grade.currentText()}")
            QTimer.singleShot(0,self._primary_action)

    @Slot(int)
    def _select_offline_rain_grade(self,_index):
        grade=self.offline_rain_grade.currentData()
        if grade is None:return
        if self.worker is not None:self.worker.set_offline_rain_grade(grade)
        self.status.setText(f"实时调度将采用“{_rain_severity_text(grade)}”离线规划方案，不执行紧急规划")

    @Slot()
    def start_simulation(self):
        if self.worker is not None:
            if self.prepared_ready and self.is_paused and self.current_full_frame is None:
                self.regenerate_pending=True;self.prepare_btn.setEnabled(False);self.start_btn.setEnabled(False)
                self.state_badge.setText("● 正在重新准备");self.status.setText("正在释放旧的基础数据…")
                self._sync_run_controls()
                self.worker.stop()
                return
            QMessageBox.information(self,"仿真已经开始","请先结束当前仿真，再重新生成基础数据。")
            return
        if not self.web_ready: QMessageBox.warning(self,"视图未就绪","请等待Cesium页面加载完成"); return
        try: cfg=self._config()
        except Exception as exc: QMessageBox.warning(self,"参数错误",str(exc)); return
        if abs(float(cfg.duration_s)-600.0)>1e-9:
            QMessageBox.warning(self,"仿真时长","离线规划固定覆盖10分钟，请将仿真时长设置为600秒后重新生成基础数据。")
            return
        if self.result_store:self.result_store.close()
        _scenario_id,_scenario_hash,scenario_dir=self._public_scenario(cfg)
        cfg.scenario_directory=str(scenario_dir)
        diagnostics_dir=Path(scenario_dir)/"diagnostics"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        diagnostics_dir.mkdir(parents=True,exist_ok=True)
        cfg.result_directory=str(diagnostics_dir)
        # Live runs keep current frames in memory; seeks recompute.
        self.result_store_path=None;self.result_store=None
        self.requested_result_path=None;self.loaded_result=False;self.seek_wait_index=None
        self.active_config=cfg; self.prepared_ready=False; self.prepared_metadata=None; self.summary_history.clear(); self.planning_results.clear();self.planning_resources.clear();self.planning_evaluation.clear();self._populate_planning_choices([]); self._refresh_parameter_actions(); self.preparation_started_at=time.perf_counter();self.run_started_at=None;self.run_elapsed_s=0.0;self.elapsed_phase="preparation";self.elapsed_label.setText("准备耗时 00:00:00");self.cache_status_label.setText("缓存检查中");self.cache_status_label.setToolTip("正在检查各模型缓存");self.cache_status_label.setStyleSheet("QLabel{color:#ff6675;background:#35131b;border:1px solid #ff3b4f;border-radius:3px;padding:3px 8px;font-weight:700}"); self.state_badge.setText("● 准备中"); self.alert_label.setText("告警 0"); self._set_scenario_editable(False);self.busy_overlay.start("正在检查并生成场景基础数据…")
        self._set_property_drawer(False)
        self.user_stopping = False; self.prepared_ready = False
        self.latest_full_frame = None; self.current_full_frame = None; self.scenario_planes = None; self.pending_frame = None; self.live_render_queue.clear();self.transfer_frame_index=-1
        self.last_transfer_page = None; self.last_sent_isls = {}

        self._frame_progress_queue.clear();self._frame_progress_last_at=0.0;self._frame_progress_timer_pending=False
        self.frame_cache.clear(); self.follow_live = True; self.is_paused = True
        self.prepare_btn.setText("正在生成基础数据…");self.prepare_btn.setEnabled(False);self.start_btn.setText("开始仿真"); self.start_btn.setEnabled(False); self.timeline.setEnabled(False)
        self.compute_progress.setValue(0); self.transfer_progress.setValue(0); self.stop_btn.setEnabled(True)
        self.thread=QThread(self); self.worker=SimulationWorker(cfg,self.result_store);self.worker.set_display_options(self._filter_options())
        
        self.worker.moveToThread(self.thread); self.thread.started.connect(self.worker.run); self.worker.prepared.connect(self._prepared); self.worker.offline_planning_ready.connect(self._offline_planning_ready); self.worker.display_frame_ready.connect(self._queue_frame); self.worker.trend_frame_ready.connect(self._update_result_trend); self.worker.frame_ready.connect(self._update_planning_views); self.worker.progress.connect(self._progress); self.worker.paused_changed.connect(self._worker_paused); self.worker.failed.connect(self._failed); self.worker.finished.connect(self._finished); self.worker.finished.connect(self.thread.quit); self.thread.finished.connect(self._thread_stopped); self.thread.finished.connect(self.thread.deleteLater); self.thread.start()
        self._sync_run_controls()
    @Slot(dict)
    def _prepared(self,data):
        if self.user_stopping:return
        self.busy_overlay.stop()
        preparation_seconds=max(0,int(time.perf_counter()-self.preparation_started_at)) if self.preparation_started_at is not None else 0
        data["preparation_elapsed_s"]=preparation_seconds
        self.elapsed_phase="prepared";self.preparation_started_at=None;self.elapsed_label.setText(f"准备耗时 {preparation_seconds//3600:02d}:{preparation_seconds//60%60:02d}:{preparation_seconds%60:02d}")
        if self.result_store and not self.loaded_result:
            scenario_reference=self.result_store.get_metadata("scenario_reference",{})
            data["scenario_id"]=scenario_reference.get("scenario_id","");data["scenario_reference"]="scenario_reference.json"
            data["scenario_orbit_path"]="base_data/orbit_positions.npy";data["scenario_traffic_path"]="base_data/traffic_timeseries.sqlite"
        if self.result_store and not self.loaded_result:
            self.result_store.set_metadata("prepared",data)
            self.result_store.set_metadata("config",asdict(self.active_config))
        self.prepared_metadata=dict(data)
        self.scenario_planes = data["planes"]
        data["layers"] = self._layer_options()
        data["priority_regions"] = list(self.active_config.priority_task_regions)
        self.frame_cache_limit = 5
        self.timeline.setRange(0, max(0, data["frames"]-1)); self.timeline.setValue(0); self.timeline.setEnabled(True)
        self.web.page().runJavaScript(f"configureScenario({json.dumps(data,ensure_ascii=False)})")
        shell_summary="；".join(f"{x.get('name','壳层')} {int(x['planes'])}面×{int(x['per_plane'])}星" for x in data.get("walker_shells",[]))
        shell_summary=shell_summary or f"每轨{data['per_plane']}颗"
        self._set_tree_children(self.scene_tree,["状态：已生成",f"轨道对象：{data['satellite_count']:,}颗",f"轨道面：{data['planes']}个",f"壳层配置：{shell_summary}",f"时间轴：{data['frames']}点 / 步进{data['step_s']:g}s",f"历元：{data['epoch']}"])
        self._set_tree_children(self.isl_tree,["状态：候选关系已生成",f"ISL候选：{data.get('isl_candidate_count',0):,}条",f"缝隙候选：{data.get('seam_candidate_count',0):,}条",f"构型：{self.isl_pattern.currentText()}",f"纬度门限：±{self.lat_limit.value():g}°"])
        self._set_tree_children(self.gateway_tree,[f"{i+1}. {gs['name']}（{gs['lat']:.4f}°, {gs['lon']:.4f}°）" for i,gs in enumerate(data['stations'])])
        for i in range(self.gateway_tree.childCount()):self.gateway_tree.child(i).setData(0,Qt.ItemDataRole.UserRole,2)
        self._set_tree_children(self.traffic_tree,["状态：空间权重已载入",f"业务网格：{data.get('traffic_cell_count',0):,}个",f"业务基准：{self.traffic_total_gbps.value():g} Gb/s",f"业务落地比例：{self.traffic_landing_percent.value():g}%",f"规划采样：{data.get('traffic_keyframe_count',0)}个 / {data.get('traffic_update_period_s',30):g}s",f"时间演化：地方时双峰曲线"])
        self._set_tree_children(self.rain_tree,["状态：参数已配置",f"来源：{self.rain_source.currentText()}","所有规划方案：按站点雨强和链路仰角计算雨衰"])
        self._set_tree_children(self.results_tree,["当前帧：等待播放","可见卫星：--","有效ISL：--","GSL：--"])
        cache_text=f"已缓存 {data.get('orbit_cache_size_mb',0):g} MB" if data.get("orbit_cache") else "按需计算";traffic_cache_text=("关闭" if not self.active_config.traffic_enabled else "已复用" if data.get("traffic_cache_reused") else "已生成" if data.get("traffic_cache") else "按需计算")
        deployment=data.get("gateway_deployment") or {}
        orbit_text=("复用" if data.get("orbit_cache_reused") else "新算") if data.get("orbit_cache") else "按需计算"
        topology_text="未变" if data.get("isl_model_reused") else "已更新"
        gateway_text=("复用" if data.get("gateway_cache_reused") else "新算") if deployment.get("mode")=="automatic" else "手动"
        rain_text=("未变" if data.get("rain_cache_reused") else "已更新") if self.active_config.rain_enabled else "关闭"
        cache_states=[("轨道",orbit_text),("ISL模型",topology_text),("业务时变",traffic_cache_text),("信关站",gateway_text),("雨衰参数",rain_text)]
        reused=sum(value in ("复用","已复用","未变") for _,value in cache_states)
        updated=sum(value in ("新算","已生成","已更新") for _,value in cache_states)
        self.cache_status_label.setText(f"缓存 {reused}复用·{updated}更新")
        self.cache_status_label.setToolTip("\n".join(f"{name}：{value}" for name,value in cache_states))
        self.cache_status_label.setStyleSheet("QLabel{color:#72ffb0;background:#0b3324;border:1px solid #20df83;border-radius:3px;padding:3px 8px;font-weight:700}")
        self.planning_results.set_gateway_deployment(deployment)
        if deployment.get("mode")=="automatic":
            self.station_table.blockSignals(True);self.station_table.setRowCount(0)
            self.station_table.setHorizontalHeaderLabels(["自动规划结果","纬度","经度","高度m","规划天线","规划信道"])
            for station in data.get("stations",[]):self._append_station(station.get("name","自动站"),station.get("lat",0),station.get("lon",0),station.get("alt",0),station.get("antenna_count",1),station.get("channel_count",1))
            self.station_table.blockSignals(False)
        else:self.station_table.setHorizontalHeaderLabels(["手动设置信关站","纬度","经度","高度m","天线数","信道数"])
        gateway_mode_text="手动设置"
        self.scene_info.setText(f"五类模型基础数据就绪\n星座：{data['satellite_count']:,}颗 / {data['planes']}个轨道面\n轨道位置：{cache_text}\n业务时变数据：{traffic_cache_text}\n星间链路：{data.get('isl_candidate_count',0):,}条候选\n信关站：{gateway_mode_text} / {len(data['stations'])}站 / 单信道2.0 Gb/s\n业务：{data.get('traffic_cell_count',0):,}个网格\n雨衰：{self.rain_source.currentText()}\n时间轴：{data['frames']:,}点，步进{data['step_s']:g}s")
        self.current_scene_node.setText(0,"当前场景（已准备）"); self.state_badge.setText("● 已准备")
        self.project_root.setExpanded(True); self.network_layer_tree.setExpanded(True); self.network_scenes_tree.setExpanded(True); self.current_scene_node.setExpanded(True)
        self.prepared_ready = True; self.is_paused = True; self.start_btn.setText("开始仿真"); self.start_btn.setEnabled(False);self.offline_plan_btn.setEnabled(True);self._refresh_parameter_actions()
        self.worker.set_paused(True);self.prepare_btn.setText("重新生成基础数据");self.prepare_btn.setEnabled(True)
        self._sync_run_controls()
        self.status.setText(f"基础数据已建立：已载入 {len(data['stations'])} 个手动设置信关站，单信道能力2.0 Gb/s。")
        self.state_badge.setText("● 场景就绪")
        self._show_notice(
            f"✓ 五类模型基础数据已就绪　星座 {data['satellite_count']:,}星　星间链路 {data.get('isl_candidate_count',0):,}候选　"
            f"手动设置信关站 {len(data['stations'])}站　单信道2.0 Gb/s　业务 {data.get('traffic_cell_count',0):,}网格　雨衰参数已配置")
        if self._one_click_running:
            self.status.setText("一键运行：生成或加载离线规划")
            QTimer.singleShot(0,self._run_offline_planning)
    @Slot(dict)
    def _queue_frame(self,data):
        # A new source frame invalidates the deduplication of UI-triggered
        # filter requests. The worker already filtered this frame once.
        self._last_ui_filter_request=None
        # "Simulation elapsed" measures the displayed t=0 -> t=end interval.
        # Initial global planning belongs to preparation/initialization and must
        # not add several seconds before simulation time has started.
        if self._simulation_clock_pending and int(data.get("index",-1))==0:
            self.run_started_at=time.perf_counter();self.run_elapsed_s=0.0
            self.elapsed_phase="simulation";self._simulation_clock_pending=False
            self.elapsed_label.setText("仿真耗时 00:00:00")
        # The simulated interval ends when the final frame has been computed
        # and delivered to Qt.  Cesium may still draw that frame afterwards;
        # map rendering is presentation time and must not inflate simulation
        # elapsed time.
        if int(data.get("index",-1))==int(data.get("total",0))-1 and self.run_started_at is not None:
            self.run_elapsed_s+=max(0.0,time.perf_counter()-self.run_started_at);self.run_started_at=None
            seconds=max(0,int(self.run_elapsed_s));self.elapsed_label.setText(f"仿真耗时 {seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        emitted_perf=data.pop("_emitted_perf",None)
        if emitted_perf is not None and self.active_config:
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "","frame_received",frame=data["index"],qt_queue_ms=round((time.perf_counter()-emitted_perf)*1000,1),pending_render_replaced=self.pending_frame is not None,transfer_in_flight=self.transfer_in_flight)
        if data.get("_display_hidden"):
            if self.seek_wait_index is not None and int(data.get("index",-1))==self.seek_wait_index:
                self.seek_wait_index=None;self.follow_live=True
                self.timeline.setValue(int(data["index"]))
            if (self.worker is not None and
                    int(data.get("index",-1))==int(data.get("total",0))-1):
                self.worker._final_frame_presented.set()
            summary=data.get("summary")
            if summary is not None:self.summary_history[data["index"]]=summary
            return
        self.latest_full_frame = data
        if self.is_paused and self._simulation_at_end():
            if self._one_click_running:self._reset_one_click_run()
            else:self._sync_run_controls()
        summary=data.get("summary")
        if summary is not None:self.summary_history[data["index"]]=summary
        if self.seeking_index is not None:
            if data["index"]!=self.seeking_index:return
            self.seeking_index=None;self.follow_live=True;self._show_full_frame(data);return
        if self.seek_wait_index is not None:
            if int(data.get("index",-1))==self.seek_wait_index:
                self.seek_wait_index=None;self.follow_live=True
                self._show_full_frame(data);self.timeline.setValue(int(data["index"]))
                self.state_badge.setText("● 运行中")
                self.status.setText(f"已到达目标 t={data['time_s']:g} s，继续实时播放")
            return
        if not self.follow_live:
            if (self.worker is not None and
                    int(data.get("index",-1))==int(data.get("total",0))-1):
                self.worker._final_frame_presented.set()
            return
        # Keep only the newest waiting map frame. The model still computes every step.
        self.frame_cache[data["index"]]=data;self.frame_cache.move_to_end(data["index"])
        while len(self.frame_cache)>self.frame_cache_limit:self.frame_cache.popitem(last=False)
        self._show_full_frame(data)

    @Slot(dict)
    def _update_result_trend(self,metrics):
        """Keep short delivery losses visible without queuing full frames."""
        chart=self.planning_evaluation.chart
        if self.planning_evaluation.gateway_scope.currentData() is not None:return
        chart.append_values(metrics["time_s"],metrics["demand_gbps"],
                            metrics["delivered_gbps"],metrics["capacity_gbps"])
        self.planning_evaluation.business_page.setTitle(
            f"业务送达与容量（Gb/s）· 当前接入业务 {metrics['access_gbps']:.2f} Gb/s · 落地比例 {100*metrics['landing_ratio']:.0f}%")

    @Slot(dict)
    def _update_planning_views(self,data):
        """Update Qt result pages from the complete frame, independently of map filtering."""
        if not data or not data.get("planning") or not self.active_config:return
        view_update_started=time.perf_counter()
        if data.get("_result_only") and self.worker is not None:
            # Keep the full frame available for details/export by reference;
            # avoid sending its large arrays through the Qt result signal.
            with self.worker._control_lock:
                full=self.worker._latest_full_frame
            if self.follow_live and full is not None and full.get("index")==data.get("index"):
                self.current_full_frame=full
        elif self.follow_live and not data.get("_result_only"):
            self.current_full_frame=data
        station_names=[x["name"] for x in self.active_config.stations]
        for selector in (self.planning_results.gateway_scope,self.planning_resources.gateway_scope,self.planning_evaluation.gateway_scope):
            _sync_gateway_scope(selector,station_names)
            selected=selector.findData(self.selected_result_gateway)
            if selected>=0 and selected!=selector.currentIndex():
                selector.blockSignals(True)
                selector.setCurrentIndex(selected)
                selector.blockSignals(False)
        active_tab=(self.planning_tabs.currentIndex()
                    if self.view_tabs.currentIndex()==getattr(self,"_result_workspace_index",-1) else -1)
        self.planning_results.update_frame(data,station_names,render=active_tab==1)
        self.planning_resources.update_frame(data,station_names,render=active_tab==2)
        self.planning_evaluation.update_frame(data,station_names,render=active_tab==3)
        append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "",
                          "result_views_updated",frame=data.get("index",-1),active_tab=active_tab,
                          update_ms=round((time.perf_counter()-view_update_started)*1000,1))
        if data["planning"].get("planning_event"):
            self.status.setText(f"慢环第 {data['planning'].get('generation',0)} 次规划已到达；快环正在按当前链路状态调度")

    def _show_full_frame(self, data):
        display_filtered=bool(data.get("_display_filtered",False))
        if display_filtered:
            if data.get("orbit_preview"):self.current_full_frame=data
            data.pop("_display_filtered",None);filter_ms=data.pop("_render_filter_ms",0)
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config and self.active_config.result_directory else "","frame_filtered",frame=data.get("index",-1),page=self._filter_options()["page"],filter_ms=filter_ms,filter_queue_ms=0,rows={name:len(data.get(name,[])) for name in ("satellites","isls","seams","gsls","traffic","satellite_traffic")})
            if self.worker is not None and not self.is_paused and self.follow_live:
                self.live_render_queue.append(data)
            else:self.pending_frame=data
            if not self.transfer_queue and not self.transfer_in_flight:self._start_transfer()
            return
        self.current_full_frame = data
        absolute_time = data.get("absolute_time", "--").replace("+00:00", "Z")
        summary=data.get("summary") or {};visible_satellites=int(summary.get("visible_satellite_count",len({row[1] for row in data["gsls"]})));same_count=int(summary.get("same_isl_count",0));cross_count=int(summary.get("cross_isl_count",len(data["isls"])-same_count))
        planning=data.get("planning") or {}; active=planning.get("active_evaluation") or {}
        labels=[f"当前帧：{data['index']+1}/{data['total']}",f"可见卫星：{visible_satellites}",f"同轨ISL：{same_count}",f"异轨ISL：{cross_count}",f"GSL：{len(data['gsls'])}",f"业务网格：{len(data.get('traffic',[]))}",f"承载业务卫星：{len(data.get('satellite_traffic',[]))}",f"慢环规划批次：{planning.get('generation',0)}",f"快环调度连接：{active.get('active_link_count',0)}",f"调度动作：{planning.get('action','--')}"]
        self._set_tree_children(self.results_tree,labels)
        self.scene_info.setText(f"UTC {absolute_time}\nt={data['time_s']:g} s · 可见卫星 {visible_satellites}\nISL {len(data['isls']):,} · GSL {len(data['gsls']):,}")
        self.results_tree.setExpanded(True)
        if not display_filtered:self._update_planning_views(data)
        # Table and chart pages do not need a hidden Cesium frame. Returning to
        # either map page requests the latest full frame through the worker.
        if hasattr(self,"planning_tabs") and self.planning_tabs.currentIndex() in (1,2,3):
            if (self.worker is not None and
                    int(data.get("index",-1))==int(data.get("total",0))-1):
                self.worker._final_frame_presented.set()
            self.pending_frame=None;self.live_render_queue.clear();self.transfer_queue.clear();self.transfer_progress.setValue(0);return
        if data.pop("_display_filtered",False):
            filter_ms=data.pop("_render_filter_ms",0)
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config and self.active_config.result_directory else "","frame_filtered",frame=data.get("index",-1),page=self._filter_options()["page"],filter_ms=filter_ms,filter_queue_ms=0,rows={name:len(data.get(name,[])) for name in ("satellites","isls","seams","gsls","traffic","satellite_traffic")})
            self.pending_frame=data
            if not self.transfer_queue and not self.transfer_in_flight:self._start_transfer()
        else:self._schedule_frame_filter(data)
    def _timeline_pressed(self):
        self.replay_render_pending_index=None
        self.timeline_dragging=True;self.follow_live=False;self.seeking_index=None
        self._timeline_preview_generation=getattr(self,"_timeline_preview_generation",0)+1
        self.render_filter_generation+=1
        if self.render_filter_future is not None and not self.render_filter_future.done():self.render_filter_future.cancel()
        # Releasing the timeline is an explicit request to play from that time.
        self.timeline_resume_after_drag=True
        if self.worker is not None:self.worker.set_seek_target(None);self.seek_wait_index=None
        self.pending_frame=None;self.live_render_queue.clear();self.transfer_queue.clear();self.transfer_progress.setValue(0)
        self._discard_transfer_on_callback=self.transfer_in_flight
        self.last_transfer_page=-1;self.last_sent_isls={}
        if self.loaded_result and self.result_playing:self._toggle_result_playback()
        elif self.worker is not None and not self.is_paused:self._toggle_pause()
        if self.web_ready:self.web.page().runJavaScript("setTimelineDragging(true)")
        self.status.setText("\u62d6\u52a8\u65f6\u95f4\u8f74\uff1a\u677e\u5f00\u540e\u4ece\u76ee\u6807\u65f6\u523b\u91cd\u65b0\u63a8\u6f14")
    def _timeline_released(self):
        self.timeline_dragging=False
        self.render_filter_generation+=1
        if self.render_filter_future is not None and not self.render_filter_future.done():self.render_filter_future.cancel()
        self._timeline_preview_generation=getattr(self,"_timeline_preview_generation",0)+1
        if self.web_ready:self.web.page().runJavaScript("setTimelineDragging(false)")
        index = self.timeline.value()
        latest=self.worker.latest_full_frame() if self.worker is not None else self.latest_full_frame
        if self.worker is not None:
            self.loaded_result=False;self.result_playing=False;self.result_play_timer.stop()
            self.seek_wait_index=index;self.follow_live=False
            self.transfer_frame_index=-1
            self.summary_history.clear();self.frame_cache.clear()
            self.worker.set_seek_target(index);self.is_paused=False;self.worker.set_paused(False)
            self.status.setText(f"正在从 t={index*self.active_config.step_s:g} s 开始推演")
            self.state_badge.setText("● 正在定位");self._sync_run_controls()
            self.timeline_resume_after_drag=False
            return
        if self.loaded_result:
            if self.worker is None:self.follow_live=True
            resume=self.timeline_resume_after_drag;self.timeline_resume_after_drag=False
            self.state_badge.setText("● 正在读取");self.status.setText(f"正在从结果包读取第 {index} 帧…")
            request_generation=self._timeline_preview_generation
            def load_and_resume(attempt=0):
                if request_generation!=self._timeline_preview_generation:return
                if not self._load_result_frame(index):
                    if attempt<50:QTimer.singleShot(100,lambda:load_and_resume(attempt+1))
                    return
                if resume and not self.result_playing:self._toggle_result_playback()
            QTimer.singleShot(0,load_and_resume);return
        # Fallback for a session without a readable result recording.
        latest=self.worker.latest_full_frame() if self.worker is not None else self.latest_full_frame
        if latest is not None and index>int(latest.get("index",-1)):
            index=int(latest["index"]);self.timeline.setValue(index)
        frame=self.frame_cache.get(index)
        if frame is None and latest is not None and index==int(latest.get("index",-1)):
            frame=latest
        preview_only=False
        if frame is None:
            frame=self._orbit_timeline_preview(index)
            preview_only=frame is not None
        if frame is not None:
            self.follow_live=False
            self.seeking_index=None
            self._show_full_frame(frame)
            self.timeline.setValue(int(frame["index"]))
            self.status.setText("历史轨道预览：仅卫星位置，未保存该帧调度与路由；点击继续仿真返回实时画面" if preview_only else
                                "已显示缓存中的完整历史帧；点击继续仿真返回实时画面")
        else:
            latest=self.worker.latest_full_frame() if self.worker is not None else self.latest_full_frame
            if latest is not None:self.timeline.setValue(int(latest["index"]))
            self.status.setText("该时刻尚未计算，或没有可用轨道缓存")
        self.timeline_resume_after_drag=False
    def _orbit_timeline_preview(self,index):
        """Build an orbit-only preview from the precomputed position cache."""
        prepared=self.prepared_metadata or {}
        path=prepared.get("orbit_cache_path")
        latest=self.worker.latest_full_frame() if self.worker is not None else self.latest_full_frame
        if not path or latest is None or index<0 or index>int(latest.get("index",-1)):
            return None
        try:
            import numpy as np
            orbit=np.load(path,mmap_mode="r")
            if index>=len(orbit):return None
            plane_by_satellite=[]
            shells=prepared.get("walker_shells") or []
            if shells:
                for shell in shells:
                    count=int(shell["per_plane"])
                    plane_by_satellite.extend(
                        int(shell["plane_offset"])+plane
                        for plane in range(int(shell["planes"])) for _ in range(count))
            else:
                per_plane=max(1,int(prepared.get("per_plane",1)))
                plane_by_satellite=[sid//per_plane for sid in range(orbit.shape[1])]
            rows=[[sid,plane_by_satellite[sid],round(float(row[0]),6),
                   round(float(row[1]),6),round(float(row[2]),1)]
                  for sid,row in enumerate(orbit[index])]
            sim_time=float(index)*float(self.active_config.step_s)
            epoch=datetime.fromisoformat(str(prepared["epoch"]).replace("Z","+00:00"))
            frame={"index":index,"total":len(orbit),"time_s":sim_time,
                   "absolute_time":(epoch+timedelta(seconds=sim_time)).isoformat(),
                   "orbit_preview":True,"satellites":rows,"isls":[],"seams":[],
                   "gsls":[],"traffic":[],"satellite_traffic":[]}
            filtered=self._filter_frame(frame,self._filter_options())
            filtered["_display_filtered"]=True
            return filtered
        except (OSError,ValueError,KeyError,IndexError):
            return None
    def _timeline_moved(self, index):
        frame = self.frame_cache.get(index)
        time_s = frame["time_s"] if frame is not None else index * self.step.value()
        self.timeline_label.setText(f"t={time_s:g} s")
    def _primary_action(self):
        if self.loaded_result:self._toggle_result_playback(); return
        if self.worker is None:
            QMessageBox.information(self,"请先生成基础数据","先点击工具栏中的“生成基础数据”，完成离线数据准备后再开始仿真。")
            return
        if not self.prepared_ready:
            return
        if self._station_rain_settings_stale():
            QMessageBox.information(self,"站点雨衰档位已改变","请重新生成基础数据与离线规划方案，再开始仿真。")
            self._reset_one_click_run()
            return
        if self.is_paused:
            restarting=self._simulation_at_end()
            if restarting:
                self.worker.set_seek_target(0)
                self.seek_wait_index=0
                self.summary_history.clear();self.frame_cache.clear()
                self.timeline.setValue(0)
            self.follow_live=True;self.seeking_index=None
            self.is_paused=False
            if restarting or self.current_full_frame is None or self.timeline.value()==0:
                self.run_elapsed_s=0.0;self.elapsed_phase="simulation";self.elapsed_label.setText("仿真耗时 00:00:00")
            self.run_started_at=None;self._simulation_clock_pending=True
            self.worker.set_paused(False);self.start_btn.setText("仿真运行中");self.start_btn.setEnabled(False);self.prepare_btn.setEnabled(False);self._refresh_parameter_actions()
            self.status.setText("时变推演运行中：正在逐步计算拓扑、时空业务和规划调度")
            self.state_badge.setText("● 运行中")
            self._sync_run_controls()
    def _toggle_pause(self):
        if self.worker is None: return
        if self.run_started_at is not None:
            self.run_elapsed_s+=max(0.0,time.perf_counter()-self.run_started_at);self.run_started_at=None
        self.is_paused=True;self.worker.set_paused(True);self.follow_live=False
        self.pending_frame=None;self.live_render_queue.clear();self.transfer_queue.clear()
        self._discard_transfer_on_callback=self.transfer_in_flight
        self.last_transfer_page=-1;self.last_sent_isls={}
        if self.web_ready:self.web.page().runJavaScript("pauseSatelliteMotion()")
        self.start_btn.setText("继续仿真");self.start_btn.setEnabled(True);self._refresh_parameter_actions()
        self.status.setText("时变推演已暂停，可查看结果或拖动时间轴");self.state_badge.setText("● 已暂停")
        self._sync_run_controls()
    @Slot(bool)
    def _worker_paused(self, paused):
        self.is_paused = paused
        at_end = self._simulation_at_end()
        if paused and self.run_started_at is not None:
            self.run_elapsed_s+=max(0.0,time.perf_counter()-self.run_started_at);self.run_started_at=None
            seconds=max(0,int(self.run_elapsed_s));self.elapsed_label.setText(f"仿真耗时 {seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        self.start_btn.setText("重新仿真" if paused and at_end else ("继续仿真" if paused else "仿真运行中"))
        self.start_btn.setEnabled(paused)
        self.state_badge.setText("● 已完成" if paused and at_end else ("● 已暂停" if paused else "● 运行中"))
        if paused and at_end and self._one_click_running:self._reset_one_click_run()
        else:self._sync_run_controls()
    def _speed_changed(self, text):
        if self.worker is not None: self.worker.set_speed(float(text.replace("×","")))
        if self.loaded_result and self.result_playing:self.result_play_timer.start(self._result_interval_ms())
    def _filter_options(self):
        planes=self.scenario_planes or self.planes.value()
        planning_page=self.planning_tabs.currentIndex() if hasattr(self,"planning_tabs") else 0
        page=(0 if self.input_view_mode=="topology" else 1) if planning_page==4 else 2
        map_visible=(self.view_tabs.currentIndex()==getattr(self,"_result_workspace_index",-1) and planning_page in (0,4))
        return {"planes":planes,"count":(3,5,0)[self.display_planes.currentIndex()],"center":(self.center_plane.value()-1)%planes,"page":page,"subpage":planning_page,"map_visible":map_visible,"bounds":self.map_view_bounds,"station_count":len(self.active_config.stations) if self.active_config else 0}

    def _sync_worker_display_options(self):
        if self.worker is not None:
            options=self._filter_options()
            full_frame=self.worker.latest_full_frame()
            request=(id(self.worker),id(full_frame),options)
            if request==getattr(self,"_last_ui_filter_request",None):return
            self._last_ui_filter_request=request
            self.worker.set_display_options(options)
            shown_frame=full_frame if self.follow_live else self.current_full_frame
            if options["map_visible"] and shown_frame is not None:self._schedule_frame_filter(shown_frame)

    def _schedule_frame_filter(self,frame):
        self.render_filter_generation+=1;generation=self.render_filter_generation;options=self._filter_options()
        if self.render_filter_future is not None and not self.render_filter_future.done():self.render_filter_future.cancel()
        submitted_at=time.perf_counter()
        def filter_job():
            started=time.perf_counter();filtered=self._filter_frame(frame,options)
            filtered["_render_filter_ms"]=round((time.perf_counter()-started)*1000,1);filtered["_render_filter_queue_ms"]=round((started-submitted_at)*1000,1)
            return filtered
        future=self.render_filter_executor.submit(filter_job);self.render_filter_future=future
        def completed(item):
            if item.cancelled():return
            try:self.filtered_frame_ready.emit(item.result(),generation)
            except Exception as exc:append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config and self.active_config.result_directory else "","render_filter_error",message=f"{type(exc).__name__}: {exc}")
        future.add_done_callback(completed)

    @Slot(dict,int)
    def _filtered_frame_ready(self,frame,generation):
        if self._closing or generation!=self.render_filter_generation:return
        frame_index=int(frame.get("index",-1))
        if self.timeline_dragging and frame_index!=self.timeline.value():return
        if self.follow_live and self.latest_full_frame is not None and frame_index<int(self.latest_full_frame.get("index",-1)):return
        if not self.follow_live and not self.timeline_dragging and self.current_full_frame is not None and frame_index!=int(self.current_full_frame.get("index",-1)):return
        append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config and self.active_config.result_directory else "","frame_filtered",frame=frame.get("index",-1),page=self._filter_options()["page"],filter_ms=frame.pop("_render_filter_ms",0),filter_queue_ms=frame.pop("_render_filter_queue_ms",0),rows={name:len(frame.get(name,[])) for name in ("satellites","isls","seams","gsls","traffic","satellite_traffic")})
        self.live_render_queue.clear();self.pending_frame=frame
        if not self.transfer_queue and not self.transfer_in_flight:self._start_transfer()

    @staticmethod
    def _filter_frame(frame, options):
        planes=options["planes"]
        count=options["count"]
        center=options["center"]
        if count == 0 or count >= planes:
            visible_planes = set(range(planes))
        else:
            radius = count // 2
            visible_planes = {(center + offset) % planes for offset in range(-radius, radius + 1)}
        visible_satellites = {row[0] for row in frame["satellites"] if row[1] in visible_planes}
        page=options["page"]
        detail_view=False
        map_bounds=options["bounds"]
        if map_bounds:
            west,south,east,north=map_bounds;lon_span=(east-west)%360;lat_span=north-south
            if lon_span<120 and lat_span<90:
                detail_view=True
                def in_view(row):
                    lat,lon=row[2],row[3];longitude_ok=west<=lon<=east if west<=east else lon>=west or lon<=east
                    return south<=lat<=north and longitude_ok
                visible_satellites&={row[0] for row in frame["satellites"] if in_view(row)}
        if page==0 and not detail_view and len(visible_satellites)>5000:
            # Sample complete orbital planes. Satellite-id stride sampling removed
            # nearly every along-track neighbour (id difference 1), while retaining
            # many cross-plane pairs (id difference per_plane), creating a false
            # impression that multi-shell constellations had no same-plane ISLs.
            plane_ids=sorted({row[1] for row in frame["satellites"] if row[0] in visible_satellites})
            satellites_by_plane={plane:[] for plane in plane_ids}
            for row in frame["satellites"]:
                if row[0] in visible_satellites:satellites_by_plane[row[1]].append(row[0])
            selected_planes=[];selected_count=0
            plane_stride=max(1,math.ceil(len(visible_satellites)/5000))
            for offset in range(0,len(plane_ids),plane_stride):
                # Two adjacent planes retain both same-plane rings and a useful
                # sample of within-shell cross-plane links.
                for plane in plane_ids[offset:offset+2]:
                    count_in_plane=len(satellites_by_plane[plane])
                    if selected_count+count_in_plane>6000:break
                    selected_planes.append(plane);selected_count+=count_in_plane
            selected_plane_set=set(selected_planes)
            visible_satellites={sid for plane in selected_plane_set for sid in satellites_by_plane[plane]}
        if page==1:
            related={int(item[0]) for row in frame.get("traffic",[]) for item in row[6]};visible_satellites&=related
        elif page==2:
            planning=frame.get("planning") or {};related=set()
            related.update(int(row[0]) for row in frame.get("satellite_traffic",[]) if float(row[1])>0)
            for plan in [planning.get("active_plan")]+list(planning.get("plans") or []):
                if not plan:continue
                related.update(int(link.get("satellite")) for link in plan.get("links",[]) if link.get("satellite") is not None)
            active=planning.get("active_evaluation") or {}
            active_feeders={int(link["satellite"]) for link in active.get("active_links",[]) if link.get("satellite") is not None}
            related.update(active_feeders)
            if related:visible_satellites&=related
            source_plan=planning.get("active_plan") or {}
            visible_satellites.update(int(link["satellite"]) for link in source_plan.get("links",[]) if link.get("satellite") is not None)
            visible_satellites.update(active_feeders)
        filtered = {k:v for k,v in frame.items() if not k.startswith("_") and k not in ("satellites","isls","seams","gsls","traffic","satellite_traffic")}
        filtered["satellites"] = [row for row in frame["satellites"] if row[0] in visible_satellites]
        filtered["isls"] = ([row for row in frame["isls"]
                             if row[0] in visible_satellites and row[1] in visible_satellites]
                            if page==0 else [])
        if page==0 and len(filtered["isls"])>12000:
            step=math.ceil(len(filtered["isls"])/12000);filtered["isls"]=filtered["isls"][::step]
        filtered["seams"] = ([row for row in frame["seams"]
                              if row[0] in visible_satellites and row[1] in visible_satellites]
                             if page==0 else [])
        filtered["gsls"] = ([row for row in frame["gsls"] if row[1] in visible_satellites]
                            if page==0 else [])
        filtered["traffic"] = frame.get("traffic",[]) if page==1 else []
        if page==1 and map_bounds:
            west,south,east,north=map_bounds
            filtered["traffic"]=[row for row in filtered["traffic"] if south<=row[1]<=north and (west<=row[2]<=east if west<=east else row[2]>=west or row[2]<=east)]
        hotspot_cells={};hotspot_clusters={};hotspot_load={}
        for traffic_row in frame.get("traffic",[]) if page in (1,2) else ():
            if not bool(traffic_row[4]):continue
            cluster_id=int(traffic_row[9]) if len(traffic_row)>9 else -1
            for allocation in traffic_row[6]:
                sid=int(allocation[0]);hotspot_cells[sid]=hotspot_cells.get(sid,0)+1;hotspot_load[sid]=hotspot_load.get(sid,0.)+float(allocation[1])
                if cluster_id>=0:hotspot_clusters.setdefault(sid,set()).add(cluster_id)
        filtered["satellite_traffic"] = ([list(row)+[hotspot_cells.get(int(row[0]),0),len(hotspot_clusters.get(int(row[0]),set())),round(hotspot_load.get(int(row[0]),0.),6)] for row in frame.get("satellite_traffic",[]) if row[0] in visible_satellites] if page in (1,2) else [])
        planning=frame.get("planning") if page==2 else None
        # The map needs the decision skeleton, not every business route.  Full
        # planning data is retained for result tabs and result-file export.
        if planning and options.get("subpage",0)==0:
            route_limit=60
            def compact_routes(rows):
                priority_rows=(row for row in rows if float(row.get("priority_gbps",0))>1e-9)
                return [{"source":int(row["source"]),"feeder":int(row["feeder"]),
                         "gateway":row.get("gateway"),"feeder_port":row.get("feeder_port"),
                         "path":row.get("path",[]),"priority_gbps":float(row["priority_gbps"])}
                        for row in sorted(priority_rows,key=lambda item:float(item.get("priority_gbps",0)),reverse=True)[:route_limit]]
            planning=dict(planning)
            source_plan=planning.get("active_plan") or (planning.get("plans") or [{}])[0]
            map_plan=dict(source_plan);map_plan["routes"]=compact_routes(source_plan.get("routes",[]))
            source_run=planning.get("active_evaluation") or {}
            feeder_gateway={int(link["satellite"]):int(link["gateway"])
                            for link in source_run.get("active_links",[])}
            station_delay={}
            for route in source_run.get("routes",[]):
                gateway=route.get("gateway",feeder_gateway.get(int(route.get("feeder",-1))))
                if gateway is None:continue
                amount=max(0.,float(route.get("demand_gbps",0)))
                weighted,volume=station_delay.get(gateway,(0.,0.))
                station_delay[gateway]=(weighted+amount*float(route.get("propagation_delay_ms",0)),volume+amount)
            map_run=dict(source_run);map_run["routes"]=compact_routes(source_run.get("routes",[]))
            map_run["station_delay_ms"]={str(gateway):round(weighted/volume,4)
                for gateway,(weighted,volume) in station_delay.items() if volume>1e-9}
            planning["active_plan"]=map_plan;planning["plans"]=[map_plan]
            planning["active_evaluation"]=map_run;planning["evaluations"]=[map_run]
            planning["map_route_limit"]=route_limit
            planning["map_routes_truncated"]=len(source_run.get("routes",[]))>len(map_run["routes"])
        filtered["planning"]=planning
        filtered["display_page"]=page
        sat_by_id={row[0]:row for row in frame["satellites"]}; gateway_links=[[] for _ in range(options["station_count"])];links_by_sat={}
        for gid,sid,elevation in frame["gsls"]:
            if 0<=gid<len(gateway_links):gateway_links[gid].append([sid,elevation])
            links_by_sat.setdefault(sid,[]).append([gid,elevation])
        visible_rows=[]
        for sid,links in links_by_sat.items():
            sat=sat_by_id[sid]
            visible_rows.append([sid,sat[1],sat[2],sat[3],sat[4],links])
        visible_rows.sort(key=lambda row:max(x[1] for x in row[5]),reverse=True)
        elevations=[row[2] for row in frame["gsls"]]
        filtered["network_summary"]={"visible_satellite_count":len(visible_rows),"gsl_count":len(frame["gsls"]),"active_gateway_count":sum(bool(x) for x in gateway_links),"average_elevation_deg":sum(elevations)/len(elevations) if elevations else 0,"gateway_links":gateway_links,"visible_satellites":visible_rows[:20]}
        return filtered
    def _plane_filter_changed(self, _value=None):
        self._sync_worker_display_options()
        if self.worker is None and self.current_full_frame is not None:self._schedule_frame_filter(self.current_full_frame)

    @Slot(int,int)
    def _map_plane_filter_changed(self,center_plane,plane_count):
        self.center_plane.blockSignals(True); self.display_planes.blockSignals(True)
        if self.scenario_planes:
            self.center_plane.setValue(max(1,min(self.scenario_planes,center_plane+1)))
        self.display_planes.setCurrentIndex({3:0,5:1,0:2}.get(plane_count,0))
        self.center_plane.blockSignals(False); self.display_planes.blockSignals(False)
        self._plane_filter_changed()
    @Slot(float,float,float,float)
    def _map_viewport_changed(self,west,south,east,north):
        bounds=(round(west,3),round(south,3),round(east,3),round(north,3))
        if bounds==self.map_view_bounds:return
        self.map_view_bounds=bounds
        self._sync_worker_display_options()
        if self.worker is None and self.current_full_frame is not None:self._schedule_frame_filter(self.current_full_frame)
    @Slot(str)
    def _traffic_details_requested(self,cell_id):
        frame=self.current_full_frame
        if not frame:return
        row=next((item for item in frame.get("traffic",[]) if str(item[0])==str(cell_id)),None)
        if row is None:return
        payload=json.dumps(row[8] if len(row)>8 else [],separators=(',',':'))
        self.web.page().runJavaScript(f"setTrafficDetails({json.dumps(str(cell_id))},{payload})")
    @staticmethod
    def _compare_planned_exits(frame,planned_links,active_links,source,demand,current_route):
        """On-demand diagnostic; never runs in the per-second simulation loop."""
        positions=frame.get("satellites",[])
        source=int(source)
        if source<0 or source>=len(positions) or not (planned_links or active_links):return [],"本帧没有规划出口"
        graph=_graph(positions,frame.get("isls",[]))
        comparison_links=list(planned_links)+list(active_links)
        targets={int(link.get("satellite",-1)) for link in comparison_links}
        best={source:(0,0.)};queue=[(0,0.,source)];reached={}
        while queue and len(reached)<len(targets):
            hop_count,length,node=heapq.heappop(queue)
            if best.get(node)!=(hop_count,length):continue
            if node in targets:reached[node]=(length,hop_count)
            for neighbor,edge_length in graph[node]:
                candidate=(hop_count+1,length+edge_length)
                if candidate<best.get(neighbor,(math.inf,math.inf)):
                    best[neighbor]=candidate
                    heapq.heappush(queue,(candidate[0],candidate[1],neighbor))
        current_feeder=int(current_route.get("feeder",-1)) if current_route else -1
        # Compare alternatives against the selected allocation, not the
        # entire source demand, which may already use several exits.
        comparison_amount=(min(float(demand),max(0.,float(current_route.get("demand_gbps",0.))))
                           if current_route else float(demand))
        candidates=[]
        active_by_key={}
        for link in active_links:
            key=(int(link.get("gateway",-1)),int(link.get("satellite",-1)))
            item=active_by_key.setdefault(key,{"rate_gbps":0.,"scheduled_gbps":0.,"gsl_distance_km":float(link.get("gsl_distance_km",0))})
            item["rate_gbps"]+=max(0.,float(link.get("rate_gbps",0)))
            item["scheduled_gbps"]+=max(0.,float(link.get("scheduled_gbps",0)))
        seen_pairs=set()
        for planned in comparison_links:
            gateway=int(planned.get("gateway",-1));feeder=int(planned.get("satellite",-1))
            if (gateway,feeder) in seen_pairs:continue
            seen_pairs.add((gateway,feeder))
            link=active_by_key.get((gateway,feeder))
            if feeder not in reached:
                candidates.append({"gateway":gateway,"feeder":feeder,"hops":None,"isl_km":None,"gsl_km":None,
                    "delay_ms":None,"spare_gbps":0.,"current":feeder==current_feeder,"enough":False,"status":"ISL不可达"})
                continue
            isl_m,hop_count=reached[feeder]
            if link is None:
                candidates.append({"gateway":gateway,"feeder":feeder,"hops":hop_count,"isl_km":round(isl_m/1000,1),
                    "gsl_km":None,"delay_ms":None,"spare_gbps":0.,"current":feeder==current_feeder,
                    "enough":False,"status":"馈电链路不可用"})
                continue
            gsl_km=max(0.,float(link.get("gsl_distance_km",0)))
            rate=max(0.,float(link.get("rate_gbps",0)))
            used=max(0.,float(link.get("scheduled_gbps",0)))
            spare=max(0.,rate-used)
            current=feeder==current_feeder and (int(current_route.get("gateway",gateway))==gateway if current_route else True)
            # The current source already occupies capacity on its selected exit.
            # Compare it with the capacity that would be available after releasing
            # its own allocation; other exits can use only their actual spare.
            usable=spare+(max(0.,float(current_route.get("demand_gbps",0))) if current else 0.)
            candidates.append({"gateway":gateway,"feeder":feeder,
                "hops":hop_count,"isl_km":round(isl_m/1000,1),"gsl_km":round(gsl_km,1),
                "delay_ms":round((isl_m/1000+gsl_km)/299.792458,3),
                "spare_gbps":round(spare,4),"current":current,
                "enough":usable+1e-6>=comparison_amount,"status":"当前承载中" if current else
                    "馈电余量足够" if spare+1e-6>=comparison_amount else "馈电余量不足"})
        candidates.sort(key=lambda item:(item["delay_ms"] is None,item["hops"] if item["hops"] is not None else math.inf,item["delay_ms"] if item["delay_ms"] is not None else math.inf,-item["spare_gbps"]))
        displayed=candidates[:5]
        gateways=sorted({item["gateway"] for item in candidates})
        for gateway in gateways:
            station_rows=[item for item in candidates if item["gateway"]==gateway]
            representative=next((item for item in station_rows if item["enough"]),station_rows[0])
            representative["station_best"]=True
            if representative not in displayed:displayed.append(representative)
        current=next((item for item in candidates if item["current"]),None)
        if current is not None and current not in displayed:displayed.append(current)
        viable=next((item for item in candidates if item["enough"] and not item["current"]),None)
        actual_delay=float(current_route.get("propagation_delay_ms",0)) if current_route else math.inf
        if current is not None and current_route and current["delay_ms"] is not None:
            current["actual_hops"]=int(current_route.get("hops",0))
            current["actual_delay_ms"]=round(actual_delay,3)
            current["extra_delay_ms"]=round(max(0.,actual_delay-current["delay_ms"]),3)
        actual_hops=int(current_route.get("hops",0)) if current_route else math.inf
        if current is not None and current["hops"] is not None and current["hops"]<actual_hops:
            conclusion="\u540c\u4e00\u51fa\u53e3\u5b58\u5728\u8df3\u6570\u66f4\u5c11\u7684\u8def\u5f84"
        elif viable is None:
            conclusion="\u5176\u4ed6\u51fa\u53e3\u5f53\u524d\u4f59\u91cf\u4e0d\u8db3\u4ee5\u627f\u8f7d\u6240\u9009\u8def\u5f84\u7684\u4e1a\u52a1\u91cf"
        elif current is None:
            conclusion="\u5b58\u5728\u53ef\u7528\u51fa\u53e3\uff0c\u9700\u6838\u67e5\u5f53\u524d\u4e1a\u52a1\u5206\u914d"
        elif viable["hops"]<actual_hops:
            conclusion="\u5b58\u5728\u8df3\u6570\u66f4\u5c11\u4e14\u4f59\u91cf\u8db3\u591f\u7684\u51fa\u53e3"
        else:
            conclusion="\u5f53\u524d\u5269\u4f59\u5bb9\u91cf\u4e0b\uff0c\u672a\u53d1\u73b0\u53ef\u66ff\u6362\u7684\u66f4\u5c11\u8df3\u51fa\u53e3\uff1b\u5176\u4ed6\u4e1a\u52a1\u53ef\u80fd\u5df2\u5360\u7528\u5bb9\u91cf"
        return displayed,conclusion+"；此处按当前 ISL 连通性和馈电口容量比较，未设置逐条 ISL 带宽上限"
    @Slot(int,int)
    def _satellite_exit_comparison_requested(self,satellite_id,frame_index):
        self._satellite_path_requested(satellite_id,frame_index,compare_exits=True)
    @Slot(int,int)
    def _satellite_path_requested(self,satellite_id,frame_index,compare_exits=False):
        detail_started_at=time.perf_counter()
        # The worker may be several frames ahead of the map. Route, geometry,
        # elevation and delay must all come from the frame the user clicked.
        frame=self.frame_cache.get(int(frame_index))
        if frame is None and self.current_full_frame is not None and int(self.current_full_frame.get("index",-1))==int(frame_index):
            frame=self.current_full_frame
        # Planning-map frames omit ISL/GSL/traffic rows to keep Cesium responsive.
        # Satellite details must use the complete frame for the same instant.
        if frame is not None and frame.get("display_page") is not None:
            full=None
            if self.current_full_frame is not None and int(self.current_full_frame.get("index",-1))==int(frame_index):
                full=self.current_full_frame
            if full is None and self.worker is not None:
                with self.worker._control_lock:
                    latest=self.worker._latest_full_frame
                    if latest is not None and int(latest.get("index",-1))==int(frame_index):full=latest
            if full is None and self.result_store is not None:
                full=self.result_store.read_frame(int(frame_index))
            if full is None:return
            frame=full
        if not frame:return
        detail_lookup_started_at=time.perf_counter()
        planning=frame.get("planning") or {};execution=planning.get("execution_plan") or planning.get("active_plan") or {}
        run=planning.get("active_evaluation") or {}
        active_routes=[row for row in run.get("routes",[]) if int(row.get("source",-1))==int(satellite_id)]
        planned_route=next((row for row in execution.get("routes",[]) if int(row.get("source",-1))==int(satellite_id)),None)
        # A source may split traffic over several planned exits.  The map shows
        # The map shows the route carrying the most traffic.
        route=max(active_routes,key=lambda row:float(row.get("demand_gbps",0))) if active_routes else planned_route
        demand_row=next((row for row in frame.get("satellite_traffic",[]) if int(row[0])==int(satellite_id)),None)
        demand=float(demand_row[1]) if demand_row else 0.;landing_demand=demand*float(self.active_config.traffic_landing_percent)/100. if self.active_config else demand
        served_cells=int(demand_row[2]) if demand_row and len(demand_row)>2 else 0
        service_cells=[];covered_cells=0;hotspot_clusters=set()
        for row in frame.get("traffic",[]):
            candidates=row[8] if len(row)>8 else []
            if any(int(candidate[0])==int(satellite_id) for candidate in candidates):covered_cells+=1
            allocation=next((item for item in (row[6] if len(row)>6 else []) if int(item[0])==int(satellite_id)),None)
            if allocation is None:continue
            cluster_id=int(row[9]) if len(row)>9 and row[9] is not None else -1
            if bool(row[4]) and cluster_id>=0:hotspot_clusters.add(cluster_id)
            service_cells.append({"id":str(row[0]),"lat":round(float(row[1]),4),"lon":round(float(row[2]),4),
                                  "allocated_gbps":round(float(allocation[1]),6),"demand_gbps":round(float(row[3]),6),
                                  "cluster_id":cluster_id if bool(row[4]) else -1})
        service_cells.sort(key=lambda item:item["allocated_gbps"],reverse=True)
        traffic_detail_ms=(time.perf_counter()-detail_lookup_started_at)*1000
        path=[int(x) for x in route.get("path",[])] if route else []
        path_edges={(min(a,b),max(a,b)) for a,b in zip(path,path[1:])}
        path_nodes=set(path)
        # Selected-route details need only its edges and this satellite's
        # neighbors. A missing route needs adjacency for a reachability check.
        # Reachability is needed only when there is business to route.  A
        # selected idle satellite should not build a 20,000-node adjacency
        # map from every ISL on each display frame.
        edge_types={};adjacency={} if not route and demand>0 else None
        same_neighbors=[];cross_neighbors=[]
        source_id=int(satellite_id)
        for edge in frame.get("isls",[]):
            a,b,kind=int(edge[0]),int(edge[1]),int(edge[2])
            if a==source_id or b==source_id:
                (same_neighbors if kind==0 else cross_neighbors).append(b if a==source_id else a)
            if adjacency is not None:
                adjacency.setdefault(a,[]).append(b)
                adjacency.setdefault(b,[]).append(a)
            elif a in path_nodes and b in path_nodes:
                key=(min(a,b),max(a,b))
                if key in path_edges:edge_types[key]=kind
        isl_detail_ms=(time.perf_counter()-detail_lookup_started_at)*1000-traffic_detail_ms
        station_links=[{"gateway":int(row[0]),"elevation_deg":round(float(row[2]),3)} for row in frame.get("gsls",[]) if int(row[1])==source_id]
        station_links.sort(key=lambda item:item["elevation_deg"],reverse=True)
        active_feeders={int(x.get("satellite",-1)) for x in run.get("active_links",[])}
        planned_feeders={int(x.get("satellite",-1)) for x in execution.get("links",[])}
        broken=[(a,b) for a,b in zip(path,path[1:]) if (min(a,b),max(a,b)) not in edge_types]
        feeder=int(route.get("feeder",path[-1] if path else -1)) if route else -1
        feeder_active=feeder in active_feeders;available=bool(active_routes) and feeder_active and not broken
        if demand<=0:reason="no_business"
        elif not route:
            spare_feeders={int(link.get("satellite",-1)) for link in run.get("active_links",[])
                           if float(link.get("rate_gbps",0))-float(link.get("scheduled_gbps",0))>1e-6}
            reached={source_id};pending=[source_id]
            found_planned=found_active=found_spare=False
            for node in pending:
                found_planned |= node in planned_feeders
                found_active |= node in active_feeders
                found_spare |= node in spare_feeders
                if found_planned and found_active and found_spare:break
                for neighbor in adjacency.get(node,[]):
                    if neighbor not in reached:
                        reached.add(neighbor);pending.append(neighbor)
            if not found_planned:reason="no_reachable_feeder"
            elif not found_active:reason="feeder_link_unavailable"
            elif not found_spare:reason="feeder_capacity_exhausted"
            else:reason="route_not_assigned"
        elif not feeder_active:reason="feeder_link_unavailable"
        elif broken:reason="isl_interrupted"
        elif not active_routes:reason="feeder_capacity_exhausted"
        else:reason="available"
        detail={"frame":frame.get("index",-1),"source":int(satellite_id),"available":available,"reason":reason,
                 "has_route":bool(route),"demand_gbps":round(landing_demand,6),"access_business_gbps":round(demand,6),
                 "delivered_gbps":round(sum(float(row.get("demand_gbps",0)) for row in active_routes),6),
                 "shown_route_gbps":round(float(route.get("demand_gbps",0)),6) if active_routes else 0.,
                 "active_route_count":len(active_routes),"served_cells":served_cells,
                "covered_cells":covered_cells,"hotspot_clusters":len(hotspot_clusters),"service_cells":service_cells,
                "is_active_feeder":int(satellite_id) in active_feeders,"is_planned_feeder":int(satellite_id) in planned_feeders,
                "same_neighbors":sorted(same_neighbors),"cross_neighbors":sorted(cross_neighbors),"station_links":station_links}
        if compare_exits:
            compare_started_at=time.perf_counter()
            comparison,conclusion=self._compare_planned_exits(frame,execution.get("links",[]),run.get("active_links",[]),satellite_id,landing_demand,route if active_routes else None)
            detail["exit_comparison"]=comparison;detail["exit_comparison_conclusion"]=conclusion
            compare_detail_ms=(time.perf_counter()-compare_started_at)*1000
        else:compare_detail_ms=0.
        if route:
            needed_positions=set(path)
            needed_positions.add(feeder)
            position_by_id={int(row[0]):row for row in frame.get("satellites",[]) if int(row[0]) in needed_positions}
            points=[[sid,position_by_id[sid][2],position_by_id[sid][3],position_by_id[sid][4]] for sid in path if sid in position_by_id]
            feeder_link=next((x for x in run.get("active_links",[])
                if int(x.get("satellite",-1))==feeder
                and (route.get("gateway") is None or int(x.get("gateway",-1))==int(route["gateway"]))
                and int(x.get("feeder_port",1))==int(route.get("feeder_port",1))),None)
            segments=[]
            for index,(a,b) in enumerate(zip(path,path[1:])):
                row_a=position_by_id.get(a);row_b=position_by_id.get(b);key=(min(a,b),max(a,b))
                distance_km=math.dist(geodetic_to_ecef(row_a[2],row_a[3],row_a[4]),geodetic_to_ecef(row_b[2],row_b[3],row_b[4]))/1000 if row_a and row_b else 0.
                segments.append({"index":index+1,"from":a,"to":b,"type":("same_plane" if edge_types.get(key)==0 else ("cross_plane" if edge_types.get(key)==1 else "broken")),
                                 "available":key in edge_types,"distance_km":round(distance_km,3),"delay_ms":round(distance_km/299.792458,4)})
            gsl=None
            if feeder_link:
                station=frame.get("stations",[])[int(feeder_link["gateway"])] if int(feeder_link["gateway"])<len(frame.get("stations",[])) else self.active_config.stations[int(feeder_link["gateway"])]
                feeder_row=position_by_id.get(feeder);gsl_distance=math.dist(geodetic_to_ecef(feeder_row[2],feeder_row[3],feeder_row[4]),geodetic_to_ecef(station["lat"],station["lon"],station.get("alt",0)))/1000 if feeder_row else 0.
                gsl={"gateway":int(feeder_link["gateway"]),"elevation_deg":float(feeder_link.get("elevation_deg",0)),"distance_km":round(gsl_distance,3),
                     "delay_ms":round(gsl_distance/299.792458,4),
                     "rain_db":float(feeder_link.get("rain_actual_db",0)),"snr_db":float(feeder_link.get("snr_db",0)),"modcod":str(feeder_link.get("modcod","--")),
                     "rate_gbps":float(feeder_link.get("rate_gbps",0)),"scheduled_gbps":float(feeder_link.get("scheduled_gbps",0))}
            detail.update(path=path,points=points,feeder=feeder,gateway=(int(feeder_link["gateway"]) if feeder_link else None),
                          hops=int(route.get("hops",max(0,len(path)-1))),distance_km=float(route.get("distance_km",0)),
                          propagation_delay_ms=float(route.get("propagation_delay_ms",sum(x["delay_ms"] for x in segments)+(gsl["delay_ms"] if gsl else 0))),segments=segments,gsl=gsl)
        payload=json.dumps(detail,ensure_ascii=False,separators=(',',':'))
        self.web.page().runJavaScript(f"setSatellitePath({int(satellite_id)},{payload})")
        append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config and self.active_config.result_directory else "",
                          "satellite_path_detail",frame=int(frame_index),satellite=int(satellite_id),
                          compare_exits=bool(compare_exits),had_route=bool(route),reason=reason,
                          selected_route=({"source":int(route.get("source",satellite_id)),"feeder":int(route.get("feeder",-1)),
                              "gateway":route.get("gateway"),"hops":int(route.get("hops",len(path)-1)),
                              "demand_gbps":float(route.get("demand_gbps",0.)),"path":list(path)} if route else None),
                          exit_comparison=detail.get("exit_comparison") if compare_exits else None,
                          exit_comparison_conclusion=detail.get("exit_comparison_conclusion") if compare_exits else None,
                          isl_count=len(frame.get("isls",[])),detail_ms=round((time.perf_counter()-detail_started_at)*1000,1),
                          traffic_detail_ms=round(traffic_detail_ms,1),isl_detail_ms=round(isl_detail_ms,1),
                          compare_detail_ms=round(compare_detail_ms,1))
    def _layer_changed(self, _checked=None):
        if not self.web_ready:
            return
        self.web.page().runJavaScript(f"setDisplayOptions({json.dumps(self._layer_options())})")
    def _layer_options(self):
        return {"satellites":self.show_sat.isChecked(),"same":self.show_same.isChecked(),
                "cross":self.show_cross.isChecked(),"gsl":self.show_gsl.isChecked(),
                "motion":self.show_motion.isChecked(),"labels":self.show_labels.isChecked(),
                "traffic":True,"serviceAreas":True,"trafficRegions":True,"trafficCoverage":False,
                "trafficLinks":True,"seam":True,"latitude":True}
    def _start_transfer(self):
        if self.live_render_queue and self.pending_frame is not None:
            # The filtered and direct-render paths can complete in either order.
            # Present the newest live frame instead of replaying an older pending
            # frame immediately after it, which makes satellites appear to step
            # backwards on the map.
            live_frame=self.live_render_queue.pop()
            pending_frame=self.pending_frame
            self.live_render_queue.clear();self.pending_frame=None
            frame=(live_frame if self.follow_live and
                   int(live_frame.get("index",-1))>=int(pending_frame.get("index",-1))
                   else pending_frame)
        elif self.live_render_queue:
            frame=self.live_render_queue.popleft()
        elif self.pending_frame is not None:
            frame=self.pending_frame;self.pending_frame=None
        else:return
        if (self.worker is not None and not self.is_paused and self.follow_live and
                int(frame.get("index",-1))<int(getattr(self,"transfer_frame_index",-1))):
            return
        self.transfer_frame_index=frame.get("index",-1);self.transfer_started_at=time.perf_counter()
        self.transfer_is_final_frame=(self.transfer_frame_index==int(frame.get("total",0))-1)
        self.transfer_frame_time=frame.get("time_s",0);self.transfer_absolute_time=frame.get("absolute_time","--")
        page=int(frame.get("display_page",0)); current_isls={self._isl_transfer_key(row):row for row in frame.get("isls",[])}
        use_isl_delta=page==0 and self.last_transfer_page==0
        if use_isl_delta:
            isl_add=[row for key,row in current_isls.items() if key not in self.last_sent_isls]
            isl_remove=[key for key in self.last_sent_isls if key not in current_isls]
        else:
            isl_add=[]; isl_remove=[]
        self.transfer_row_counts={name:len(frame.get(name,[])) for name in ("satellites","isls","seams","gsls","traffic","satellite_traffic")}
        self.transfer_row_counts.update({"isl_add":len(isl_add),"isl_remove":len(isl_remove),"isl_retained":len(current_isls)-len(isl_add) if use_isl_delta else 0})
        head={k:v for k,v in frame.items() if k not in ("satellites","isls","seams","gsls","traffic","satellite_traffic")}
        head["isl_delta"]=use_isl_delta
        commands=[f"beginFrame({json.dumps(head,separators=(',',':'))})"]
        transfer_rows={name:frame[name] for name in ("satellites","seams","gsls")}
        coverage_counts={}
        for row in frame["traffic"]:
            for candidate in row[8]:coverage_counts[int(candidate[0])]=coverage_counts.get(int(candidate[0]),0)+1
        transfer_rows["satellite_traffic"]=[[row[0],row[1],row[2],coverage_counts.get(int(row[0]),0)]+list(row[3:]) for row in frame["satellite_traffic"]]
        if self.prepared_metadata and self.prepared_metadata.get("traffic_cells"):
            compact=[]
            for row in frame["traffic"]:
                elevations={int(item[0]):item[1] for item in row[8]}
                allocations=[[item[0],item[1],elevations.get(int(item[0]),0.0)] for item in row[6]]
                compact.append([row[0],row[3],row[4],row[5],allocations,row[7],row[9],len(row[8])])
            transfer_rows["traffic_dynamic"]=compact
        else:
            transfer_rows["traffic"]=frame["traffic"]
        if use_isl_delta:
            transfer_rows["isls_add"]=isl_add;transfer_rows["isls_remove"]=isl_remove
        else:transfer_rows["isls"]=frame["isls"]
        for name,size in (("satellites",5000),("isls",10000),("isls_add",10000),("isls_remove",10000),("seams",5000),("gsls",5000),("traffic",2000),("traffic_dynamic",2000),("satellite_traffic",2000)):
            rows=transfer_rows.get(name,[])
            for i in range(0,len(rows),size):commands.append(f"appendFrameData('{name}',{json.dumps(rows[i:i+size],separators=(',',':'))})")
        self.last_transfer_page=page
        self.last_sent_isls=current_isls if page==0 else {}
        commands.append("JSON.stringify(finishFrame())")
        self.transfer_queue=commands; self.transfer_progress.setMaximum(len(commands)); self.transfer_progress.setValue(0); self._send_next()
    @staticmethod
    def _isl_transfer_key(row):
        a,b=int(row[0]),int(row[1]);return f"{min(a,b)}:{max(a,b)}:{int(row[2]) if len(row)>2 else 0}"
    def _send_next(self):
        if self.transfer_in_flight:return
        if not self.transfer_queue:
            if self.live_render_queue or self.pending_frame is not None:self._start_transfer()
            return
        command=self.transfer_queue.pop(0)
        done=self.transfer_progress.maximum()-len(self.transfer_queue)
        kind=("finish" if command.startswith("JSON.stringify(finishFrame") else
              "begin" if command.startswith("beginFrame") else
              command.split("'",2)[1] if command.startswith("appendFrameData('") else "other")
        command_started_at=time.perf_counter()
        # Return the JS execution time separately from the Qt/WebEngine
        # callback latency. The latter includes IPC and event-loop waiting.
        timed_command=("(()=>{const __start=performance.now();"
            f"const __value=({command});"
            "return JSON.stringify({js_ms:performance.now()-__start,value:__value});})()")
        self.transfer_in_flight=True
        self.web.page().runJavaScript(timed_command,
            lambda result:self._transfer_done(done,result,kind,command_started_at))
    def _update_absolute_time_display(self,*_args):
        raw=getattr(self,"transfer_absolute_time",None)
        if not raw or raw=="--" or not self.active_config:
            self.absolute_time_label.setText("--")
            return
        try:
            instant=datetime.fromisoformat(str(raw).replace("Z","+00:00"))
            if instant.tzinfo is None:instant=instant.replace(tzinfo=timezone.utc)
            offset=int(self.timezone_display.currentData() or 0)
            shown=instant.astimezone(timezone(timedelta(hours=offset)))
            self.absolute_time_label.setText(shown.strftime("%Y-%m-%d %H:%M:%S")+(" +08:00" if offset else " Z"))
        except ValueError:
            self.absolute_time_label.setText(str(raw))

    def _transfer_done(self,value,result=None,kind="other",command_started_at=None):
        callback_ms=((time.perf_counter()-command_started_at)*1000
                     if command_started_at is not None else 0.)
        try:
            envelope=json.loads(result) if isinstance(result,str) else {}
            js_ms=float(envelope.get("js_ms",0.))
            result=envelope.get("value")
        except (ValueError,TypeError,AttributeError):
            js_ms=0.
        if self.active_config and (callback_ms>=100. or getattr(self,"transfer_is_final_frame",False)):
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "",
                "frame_transfer_command",frame=getattr(self,"transfer_frame_index",-1),
                command_index=value,command_kind=kind,
                callback_ms=round(callback_ms,1),js_ms=round(js_ms,1),
                callback_wait_ms=round(max(0.,callback_ms-js_ms),1))
        self.transfer_in_flight=False;self.transfer_progress.setValue(value)
        if self._discard_transfer_on_callback:
            self._discard_transfer_on_callback=False
            QTimer.singleShot(0,self._send_next)
            return
        if not self.transfer_queue and self.active_config:
            if self.loaded_result and self.replay_render_pending_index==getattr(self,"transfer_frame_index",-1):
                self.replay_render_pending_index=None
            if not self.timeline_dragging:
                self.timeline.setValue(getattr(self,"transfer_frame_index",0));self.timeline_label.setText(f't={getattr(self,"transfer_frame_time",0):g} s')
                self._update_absolute_time_display()
            try:
                render_metrics=json.loads(result) if isinstance(result,str) and result.startswith("{") else (result if isinstance(result,dict) else {})
            except (ValueError, TypeError):
                render_metrics={}
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "","frame_render_transfer_finished",frame=getattr(self,"transfer_frame_index",-1),transfer_ms=round((time.perf_counter()-getattr(self,"transfer_started_at",time.perf_counter()))*1000,1),js_render_ms=render_metrics.get("render_ms"),js_regions_ms=render_metrics.get("regions_ms"),js_traffic_panel_ms=render_metrics.get("traffic_panel_ms"),js_planning_ms=render_metrics.get("planning_ms"),rows=getattr(self,"transfer_row_counts",{}),replacement_waiting=self.pending_frame is not None)
            if self.worker is not None and getattr(self,"transfer_is_final_frame",False):
                self.worker._final_frame_presented.set()
        QTimer.singleShot(0,self._send_next)
        if self._thread_cleanup_pending and not self.transfer_in_flight and not self.transfer_queue:
            self._thread_cleanup_pending=False
            QTimer.singleShot(0,self._thread_stopped)

    def _save_simulation_data(self):
        tables=(
            ("调度执行_执行时序",self.planning_resources.history),
            ("调度执行_信关站资源",self.planning_resources.deployment),
            ("调度执行_馈电链路",self.planning_resources.links),
            ("效能评估_关键事件",self.planning_evaluation.events),
        )
        if not any(table.rowCount() for _,table in tables) and not self.planning_evaluation.chart.rows:
            QMessageBox.information(self,"保存仿真数据","当前还没有调度执行或效能评估数据。")
            return
        root=QFileDialog.getExistingDirectory(self,"选择仿真数据保存位置",str(ROOT))
        if not root:return
        output=Path(root)/f"仿真数据_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            output.mkdir(parents=True,exist_ok=False)
            (output/"调度执行_摘要.txt").write_text(self.planning_resources.summary.text(),encoding="utf-8")
            (output/"效能评估_摘要.txt").write_text(self.planning_evaluation.summary.text(),encoding="utf-8")
            for name,table in tables:
                columns=[column for column in range(table.columnCount()) if not table.isColumnHidden(column)]
                with (output/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow([table.horizontalHeaderItem(column).text() if table.horizontalHeaderItem(column) else f"第{column+1}列" for column in columns])
                    for row in range(table.rowCount()):
                        writer.writerow([table.item(row,column).text() if table.item(row,column) else "" for column in columns])
            for name,headers,chart in (
                ("效能评估_业务容量",["时刻 s","落地需求 Gb/s","已送达 Gb/s","可用链路容量 Gb/s"],self.planning_evaluation.chart),
                ("效能评估_传播时延",["时刻 s","加权平均时延 ms","P95时延 ms"],self.planning_evaluation.delay_chart),
            ):
                with (output/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                    writer=csv.writer(stream);writer.writerow(headers);writer.writerows(chart.rows)
            if not self.planning_evaluation.save_charts_image(output/"效能评估_趋势图.png"):
                raise OSError("效能评估趋势图保存失败")
            self.status.setText(f"仿真数据已保存到 {output}")
            QMessageBox.information(self,"保存仿真数据",f"已保存到：\n{output}")
        except Exception as exc:
            QMessageBox.critical(self,"保存仿真数据失败",f"{type(exc).__name__}: {exc}")

    def _export_all_result_tables(self):
        tables=(
            ("规划方案_规划批次",self.planning_results.plans),
            ("规划方案_馈电链路",self.planning_results.plan_links),
            ("调度执行_执行时序",self.planning_resources.history),
            ("调度执行_信关站资源",self.planning_resources.deployment),
            ("调度执行_馈电链路",self.planning_resources.links),
            ("效能评估_关键事件",self.planning_evaluation.events),
        )
        if not any(table.rowCount() for _name,table in tables):
            QMessageBox.information(self,"导出全部表格","当前还没有可导出的表格数据。")
            return
        root=QFileDialog.getExistingDirectory(self,"选择全部表格的导出位置",str(ROOT))
        if not root:return
        output=Path(root)/f"规划调度表格_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            output.mkdir(parents=True,exist_ok=False)
            index_rows=[]
            for name,table in tables:
                path=output/f"{name}.csv"
                if name=="规划方案_馈电链路" and self.planning_results.offline_catalog:
                    headers=["生效时刻","雨衰工况","信关站","规划馈电卫星","5分钟采样最低仰角","规划采用雨衰 dB","Es/N0 dB","调制编码","规划容量 Gb/s","站点雨况设定","TLE名称","TLE第1行","TLE第2行"]
                    rows=[]
                    for plan in self.planning_results.offline_catalog:
                        valid_from=float(plan.get("valid_from_s",0));time_text=f"{int(valid_from//60):02d}:{int(valid_from%60):02d}"
                        for link in plan.get("links",[]):
                            rows.append([time_text,_rain_severity_text(plan.get("rain_grade","--")),f"GW-{int(link.get('gateway',0))+1:02d}",
                                f"SAT-{int(link.get('satellite',0))+1:05d}",f"{float(link.get('elevation_deg',0)):.2f}°",
                                f"{float(link.get('rain_attenuation_db',0)):.2f}",f"{float(link.get('snr_db',0)):.2f}",link.get("modcod","--"),
                                f"{float(link.get('rate_gbps',0)):.3f}",_station_rain_setting_text(link.get("rain_severity","--")),
                                (link.get("tle") or {}).get("name",""),(link.get("tle") or {}).get("line1",""),(link.get("tle") or {}).get("line2","")])
                    with path.open("w",encoding="utf-8-sig",newline="") as stream:
                        writer=csv.writer(stream);writer.writerow(headers);writer.writerows(rows)
                    index_rows.append([name,len(rows),path.name]);continue
                columns=[column for column in range(table.columnCount()) if not table.isColumnHidden(column)]
                with path.open("w",encoding="utf-8-sig",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow([(table.horizontalHeaderItem(column).text() if table.horizontalHeaderItem(column) else f"第{column+1}列") for column in columns])
                    for row in range(table.rowCount()):writer.writerow([(table.item(row,column).text() if table.item(row,column) else "") for column in columns])
                index_rows.append([name,table.rowCount(),path.name])
            with (output/"表格清单.csv").open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.writer(stream);writer.writerow(["表格名称","数据行数","文件名称"]);writer.writerows(index_rows)
            QMessageBox.information(self,"导出完成",f"全部表格已保存到：\n{output}")
            self.status.setText(f"全部表格已导出到 {output}")
        except Exception as exc:
            QMessageBox.critical(self,"导出失败",f"{type(exc).__name__}: {exc}")

    def export_basic_data(self):
        """导出生成基础数据阶段产生的离线资产，不依赖动态仿真帧。"""
        if self.active_config is None or self.prepared_metadata is None:
            QMessageBox.information(self,"尚无基础数据","请先点击“生成基础数据”，等待离线场景建立完成。")
            return
        folder=QFileDialog.getExistingDirectory(self,"选择基础数据导出目录",str(ROOT))
        if not folder:return
        out=Path(folder);cfg=self.active_config;prepared=self.prepared_metadata
        try:
            (out/"scenario_config.json").write_text(json.dumps(asdict(cfg),ensure_ascii=False,indent=2),encoding="utf-8")
            manifest={"asset_type":"offline_basic_data","generated_at":datetime.now().astimezone().isoformat(),
                      "satellite_count":prepared.get("satellite_count",0),"planes":prepared.get("planes",0),
                      "per_plane":prepared.get("per_plane",0),"isl_candidate_count":prepared.get("isl_candidate_count",0),
                      "seam_candidate_count":prepared.get("seam_candidate_count",0),"gateway_count":len(cfg.stations),
                      "traffic_cell_count":prepared.get("traffic_cell_count",0),"epoch":prepared.get("epoch"),
                      "contains_dynamic_frames":False,"contains_orbit_position_cache":bool(prepared.get("orbit_cache"))}
            orbit_cache_source=Path(str(prepared.get("orbit_cache_path","")))
            if prepared.get("orbit_cache") and orbit_cache_source.is_file():
                shutil.copy2(orbit_cache_source,out/"orbit_positions.npy");manifest["orbit_position_cache"]="orbit_positions.npy";manifest["orbit_cache_size_mb"]=prepared.get("orbit_cache_size_mb",0)
            tle_asset_source=Path(str(prepared.get("tle_asset_path","")))
            if tle_asset_source.is_file():
                shutil.copy2(tle_asset_source,out/"satellites.tles");manifest["satellite_tles"]="satellites.tles";manifest["tle_asset_hash"]=prepared.get("tle_asset_hash","")
            traffic_cache_source=Path(str(prepared.get("traffic_cache_path","")))
            if prepared.get("traffic_cache") and traffic_cache_source.is_file():
                source_db=sqlite3.connect(str(traffic_cache_source));target_db=sqlite3.connect(str(out/"traffic_timeseries.sqlite"));source_db.backup(target_db);target_db.close();source_db.close();manifest["traffic_timeseries_cache"]="traffic_timeseries.sqlite"
            topology_cache_source=Path(str(prepared.get("topology_cache_path","")))
            if topology_cache_source.is_file():
                shutil.copy2(topology_cache_source,out/"isl_candidates.npz");manifest["isl_candidates_cache"]="isl_candidates.npz"
            isl_model_source=Path(str(prepared.get("isl_model_path","")))
            if prepared.get("isl_model_path") and isl_model_source.is_file():
                shutil.copy2(isl_model_source,out/"isl_model.json");manifest["isl_model"]="isl_model.json"
            rain_model_source=Path(str(prepared.get("rain_model_path","")))
            if prepared.get("rain_model_path") and rain_model_source.is_file():
                shutil.copy2(rain_model_source,out/"rain_model.json");manifest["rain_model"]="rain_model.json"
            offline_plan_source=Path(cfg.scenario_directory)/"base_data"/"offline_plans.json" if cfg.scenario_directory else Path()
            if cfg.scenario_directory and offline_plan_source.is_file():
                shutil.copy2(offline_plan_source,out/"offline_plans.json")
                try:
                    offline_data=json.loads(offline_plan_source.read_text(encoding="utf-8"));stats=offline_data.get("statistics") or {}
                    manifest["offline_planning"]={"file":"offline_plans.json","planning_spec_hash":offline_data.get("planning_spec_hash",""),"plan_count":len(offline_data.get("plans",[])),**stats}
                except (OSError,ValueError,TypeError):manifest["offline_planning"]={"file":"offline_plans.json"}
            (out/"basic_assets_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
            with (out/"gateways.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);w.writerow(["gateway_id","name","latitude_deg","longitude_deg","altitude_m","antenna_count","channel_count"])
                for gid,gs in enumerate(cfg.stations):w.writerow([gid,gs["name"],gs["lat"],gs["lon"],gs.get("alt",0),gs.get("antenna_count",20),gs.get("channel_count",gs.get("antenna_count",20))])
            (out/"gateway_deployment.json").write_text(json.dumps(prepared.get("gateway_deployment",{}),ensure_ascii=False,indent=2),encoding="utf-8")
            manifest["gateway_deployment"]="gateway_deployment.json"
            candidates=[];seams=[]
            if topology_cache_source.is_file():
                import numpy as np
                with np.load(topology_cache_source) as stored_topology:
                    candidates=stored_topology["candidates"].tolist();seams=stored_topology["seams"].tolist()
            else:
                shell_runs=prepared.get("walker_shells") or [{"planes":cfg.planes,"per_plane":max(1,int(prepared.get("per_plane",cfg.satellite_count//max(1,cfg.planes)))),"satellite_offset":0}]
                for shell in shell_runs:
                    local,local_seams=make_candidates(int(shell["planes"]),int(shell["per_plane"]),cfg.isl_pattern,cfg.seam_enabled,int(shell["planes"])-1)
                    offset=int(shell.get("satellite_offset",0));candidates.extend((a+offset,b+offset,k) for a,b,k in local);seams.extend((a+offset,b+offset,k) for a,b,k in local_seams)
            seam_pairs={(a,b) for a,b,_kind in seams}
            with (out/"isl_candidates.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);w.writerow(["source_satellite","target_satellite","link_type","seam_candidate"])
                for a,b,kind in candidates:w.writerow([a,b,"same_plane" if kind==0 else "cross_plane",False])
                for a,b,kind in seams:w.writerow([a,b,"cross_plane",(a,b) in seam_pairs])
            table=load_modcod_table(cfg.modcod_table_path) if cfg.modcod_table_path else (S2_AND_S2X_MODCOD_TABLE if cfg.planning_selection_strategy=="slot_tracking" else DEFAULT_MODCOD_TABLE)
            with (out/"modcod_table.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f);w.writerow(["modcod","minimum_snr_db","spectral_efficiency","rate_gbps"])
                for row in table:w.writerow([row.name,row.minimum_snr_db,row.spectral_efficiency,"" if row.rate_gbps is None else row.rate_gbps])
            source_files=[]
            for raw,name in ((cfg.tle_path,"source_tles.txt"),(cfg.traffic_grid_path,"traffic_grid.csv"),(cfg.modcod_table_path,"source_modcod_table.csv")):
                if raw and Path(raw).is_file():shutil.copy2(raw,out/name);source_files.append(name)
            manifest["copied_source_files"]=source_files
            (out/"basic_assets_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
            QMessageBox.information(self,"基础数据导出完成",f"已导出到：\n{out}\n\n不包含时变仿真帧。")
            self.status.setText(f"基础数据已导出到 {out}")
        except Exception as exc:
            QMessageBox.critical(self,"导出基础数据失败",f"{type(exc).__name__}: {exc}")

    def export_results(self):
        if self.active_config is None or self.current_full_frame is None:
            QMessageBox.information(self,"暂无结果","请先生成场景并至少计算一个时间点。")
            return
        folder=QFileDialog.getExistingDirectory(self,"选择导出目录",str(ROOT))
        if not folder:return
        out=Path(folder); frame=self.current_full_frame; cfg=self.active_config
        try:
            (out/"scenario_config.json").write_text(json.dumps(asdict(cfg),ensure_ascii=False,indent=2),encoding="utf-8")
            station_names=[x["name"] for x in cfg.stations]
            summary_fields=["index","time_s","absolute_time","compute_ms","satellite_count","same_isl_count","cross_isl_count","seam_disabled_count","gsl_count","visible_satellite_count","active_gateway_count","average_elevation_deg","max_elevation_deg"]+[f"gateway_{i}_{name}_visible_count" for i,name in enumerate(station_names)]
            with (out/"time_series_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.DictWriter(f,fieldnames=summary_fields); w.writeheader()
                for item in (self.summary_history[k] for k in sorted(self.summary_history)):
                    row={key:item.get(key,"") for key in summary_fields}
                    for i,name in enumerate(station_names): row[f"gateway_{i}_{name}_visible_count"]=item["station_visible_counts"][i]
                    w.writerow(row)
            same_neighbors={}; cross_neighbors={}; sat_gateways={}
            for a,b,kind in frame["isls"]:
                target=same_neighbors if kind==0 else cross_neighbors
                target.setdefault(a,[]).append(b); target.setdefault(b,[]).append(a)
            for gid,sid,elevation in frame["gsls"]: sat_gateways.setdefault(sid,[]).append(f"{gid}:{station_names[gid]}:{elevation:.4f}")
            with (out/"current_satellites.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["satellite_id","plane","slot","latitude_deg","longitude_deg","altitude_m","same_plane_neighbors","cross_plane_neighbors","visible_gateways(gid:name:elevation_deg)"])
                for sid,plane,lat,lon,alt in frame["satellites"]: w.writerow([sid,plane+1,sid%(len(frame["satellites"])//cfg.planes)+1,lat,lon,alt,";".join(map(str,same_neighbors.get(sid,[]))),";".join(map(str,cross_neighbors.get(sid,[]))),";".join(sat_gateways.get(sid,[]))])
            with (out/"current_isls.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["source_satellite_id","target_satellite_id","type"]); w.writerows((a,b,"same_plane" if kind==0 else "cross_plane") for a,b,kind in frame["isls"])
            with (out/"current_gsls.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["gateway_id","gateway_name","satellite_id","elevation_deg"]); w.writerows((gid,station_names[gid],sid,elevation) for gid,sid,elevation in frame["gsls"])
            with (out/"current_gateways.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["gateway_id","name","latitude_deg","longitude_deg","altitude_m","antenna_count","channel_count","min_elevation_deg","max_gsl_km","visible_satellite_count","visible_satellite_ids"])
                for gid,gs in enumerate(cfg.stations):
                    ids=[sid for g,sid,_e in frame["gsls"] if g==gid]; w.writerow([gid,gs["name"],gs["lat"],gs["lon"],gs["alt"],gs.get("antenna_count",20),gs.get("channel_count",gs.get("antenna_count",20)),cfg.min_elevation_deg,cfg.max_gsl_km,len(ids),";".join(map(str,ids))])
            with (out/"current_traffic_cells.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["cell_id","latitude_deg","longitude_deg","demand_gbps","dense_cluster_member","unassigned_gbps","allocations(satellite_id:gbps)","local_hour","visible_satellite_count","dense_cluster_id"])
                for row in frame.get("traffic",[]):
                    w.writerow([row[0],row[1],row[2],row[3],row[4],row[5],
                                ";".join(f"{sid}:{value:.6f}" for sid,value in row[6]),
                                row[7],len(row[8]),row[9] if len(row)>9 else -1])
            with (out/"current_satellite_traffic.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f); w.writerow(["satellite_id","assigned_gbps","served_cell_count"])
                w.writerows(frame.get("satellite_traffic",[]))
            planning=frame.get("planning")
            if planning:
                with (out/"current_gateway_deployment.csv").open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.writer(f);w.writerow(["gateway_id","gateway_name","visible_satellites","planned_channels","used_channels","recommended_antennas","minimum_connection_satisfied","scope"])
                    for row in planning.get("gateway_deployment",{}).get("stations",[]):
                        w.writerow([row["gateway"],row["name"],row["visible_satellites"],row["planned_channels"],row["used_channels"],row["recommended_antennas"],row["minimum_connection_satisfied"],"current_site_set_evaluation"])
                with (out/"current_slow_loop_plan.csv").open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.writer(f); w.writerow(["plan_id","plan_name","is_active","planned_gsl_count","gateway_count","planned_capacity_gbps","demand_gbps","reachable_demand_gbps","average_isl_hops","business_weighted_hops","weighted_propagation_delay_ms","p95_propagation_delay_ms","maximum_propagation_delay_ms","latency_scope"])
                    for plan in planning.get("plans",[]):
                        w.writerow([plan["id"],plan["name"],plan["id"]==planning.get("active_plan_id"),len(plan["links"]),plan["gateway_count"],plan["total_capacity_gbps"],plan["total_demand_gbps"],plan["reachable_demand_gbps"],plan["average_hops"],plan.get("business_weighted_hops",0),plan.get("business_propagation_delay_ms",0),plan.get("p95_propagation_delay_ms",0),plan.get("maximum_propagation_delay_ms",0),plan.get("latency_scope","")])
                with (out/"current_planning_routes.csv").open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.writer(f);w.writerow(["plan_id","source_satellite","feeder_satellite","gateway_id","feeder_port","isl_hops","distance_km","demand_gbps","path"])
                    for plan in planning.get("plans",[]):
                        for route in plan.get("routes",[]):w.writerow([plan["id"],route["source"],route["feeder"],route.get("gateway",""),route.get("feeder_port",1),route["hops"],route["distance_km"],route["demand_gbps"],"->".join(map(str,route["path"]))])
                with (out/"current_schedule_links.csv").open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.writer(f); w.writerow(["gateway_id","gateway_name","satellite_id","feeder_port","elevation_deg","snr_db","modcod","array_mode_m","power_factor_rho","rate_gbps","scheduled_gbps","utilization","belongs_to_slow_plan","fast_loop_substitute"])
                    plan=planning.get("active_plan") or {};planned={(x["gateway"],x["satellite"],x.get("feeder_port",1)) for x in plan.get("links",[])}
                    for actual in (planning.get("active_evaluation") or {}).get("active_links",[]):
                        gid=actual["gateway"];port=actual.get("feeder_port",1);pair=(gid,actual["satellite"],port)
                        w.writerow([gid,station_names[gid],actual["satellite"],port,actual["elevation_deg"],actual["snr_db"],actual["modcod"],actual.get("array_mode",1),actual.get("power_factor",1),actual["rate_gbps"],actual.get("scheduled_gbps",0),actual.get("utilization",0),pair in planned,actual.get("is_substitute",False)])
            QMessageBox.information(self,"导出完成",f"已导出到：\n{out}")
            self.status.setText(f"结果已导出到 {out}")
        except Exception as exc:
            QMessageBox.critical(self,"导出失败",str(exc))
    @Slot(int,str)
    def _progress(self,value,text):
        progress_started_at=time.perf_counter()
        if self.user_stopping:return
        if (self.elapsed_phase=="simulation" and self.speed.currentIndex()==0
                and str(text).startswith("第 ") and self.worker is not None):
            # Progress is a current-state display. Retaining every delayed
            # frame makes its timer replay stale values after the simulation
            # has moved on or finished.
            self._frame_progress_queue[:]=[(value,text)]
            self._show_next_frame_progress()
        else:
            self.compute_progress.setValue(value);self.status.setText(text)
        if self.elapsed_phase=="preparation" or (self.offline_planning_started_at is not None and str(text).startswith(("离线规划","逐时隙规划"))):
            self.busy_overlay.set_progress(value,text)
        if "业务缓存" in text:self.cache_status_label.setText("业务缓存生成中")
        elif "轨道缓存" in text:self.cache_status_label.setText("轨道缓存生成中")
        progress_ms=(time.perf_counter()-progress_started_at)*1000
        if progress_ms>=100. and self.active_config:
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "",
                "simulation_progress_ui_slow",elapsed_ms=round(progress_ms,1),value=value)
    def _show_next_frame_progress(self):
        if not self._frame_progress_queue or self._frame_progress_timer_pending:return
        remaining=0.85-(time.perf_counter()-self._frame_progress_last_at)
        if self._frame_progress_last_at and remaining>0:
            self._frame_progress_timer_pending=True
            QTimer.singleShot(max(1,math.ceil(remaining*1000)),self._resume_frame_progress)
            return
        value,text=self._frame_progress_queue.pop(0)
        self.compute_progress.setValue(value);self.status.setText(text)
        self._frame_progress_last_at=time.perf_counter()
        if self._frame_progress_queue:self._show_next_frame_progress()
    def _resume_frame_progress(self):
        self._frame_progress_timer_pending=False
        self._show_next_frame_progress()
    @Slot(str)
    def _failed(self,text):
        if self.user_stopping:return
        self._frame_progress_queue.clear()
        self.busy_overlay.stop();self.offline_planning_started_at=None
        self._reset_one_click_run()
        if self.run_started_at is not None:self.run_elapsed_s+=max(0.0,time.perf_counter()-self.run_started_at);self.run_started_at=None
        if self._closing:return
        QMessageBox.critical(self,"仿真失败",text); self.status.setText(text); self.state_badge.setText("● 错误"); self.alert_label.setText("告警 1")
    @Slot()
    def _finished(self):
        finished_started_at=time.perf_counter()
        if self.user_stopping:return
        self._frame_progress_queue.clear()
        self.busy_overlay.stop()
        self._reset_one_click_run()
        if self.run_started_at is not None:self.run_elapsed_s+=max(0.0,time.perf_counter()-self.run_started_at);self.run_started_at=None
        self.start_btn.setText("开始仿真"); self.start_btn.setEnabled(False); self.stop_btn.setEnabled(False); self.status.setText(self.status.text()+"；仿真结束"); self.state_badge.setText("● 已结束")
        if self.active_config:
            append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "",
                "simulation_finished_ui",elapsed_ms=round((time.perf_counter()-finished_started_at)*1000,1))
    def _thread_stopped(self):
        if (self.worker is not None and self.worker.completed_naturally and
                self.transfer_in_flight and getattr(self,"transfer_is_final_frame",False)):
            # The completion signal can arrive while the final Cesium frame
            # is in flight. Keep GUI teardown off that frame's callback path.
            self._thread_cleanup_pending=True
            if self.active_config:
                append_diagnostic(str(Path(self.active_config.result_directory)/"time_variation.jsonl") if self.active_config.result_directory else "",
                    "simulation_cleanup_deferred",frame=getattr(self,"transfer_frame_index",-1))
            return
        if self._closing:
            self.worker=None;self.thread=None
            QTimer.singleShot(0,self.close)
            return
        if self.worker is not None and self.worker.completed_naturally and not self.user_stopping:
            audit_directory=self.worker.audit_directory
            # Only the final frame remains useful after the worker exits: there
            # is no worker to seek and regenerate earlier in-memory frames.
            self.frame_cache.clear()
            self.worker._latest_full_frame=None
            self.worker._offline_catalog=[]
            self.worker=None;self.thread=None;self.prepared_ready=False
            if self.result_store is not None:
                self.loaded_frame_indices=self.result_store.frame_indices()
                self.loaded_result=bool(self.loaded_frame_indices)
                self.result_frame_position=max(0,len(self.loaded_frame_indices)-1)
                self.result_playing=False
            self.offline_planning_started_at=None;self.busy_overlay.stop()
            self.prepare_btn.setText("生成基础数据");self.prepare_btn.setEnabled(True)
            self.start_btn.setEnabled(self.loaded_result);self.start_btn.setText("播放结果" if self.loaded_result else "开始仿真");self.stop_btn.setEnabled(self.loaded_result)
            self._set_scenario_editable(True);self._refresh_parameter_actions()
            self.status.setText("仿真完成；天线核查文件："+audit_directory if audit_directory else "仿真完成；可继续查看和导出结果")
            self.state_badge.setText("● 已完成")
            # _finished() resets the one-click action while the worker still
            # exists. Re-evaluate it after the thread has actually exited.
            self._sync_run_controls()
            return
        self.busy_overlay.stop();self.offline_planning_started_at=None
        restart_preparation=self.regenerate_pending;self.regenerate_pending=False
        restart_all=self._run_all_after_stop;self._run_all_after_stop=False
        self.worker = None; self.thread = None; self.prepared_ready = False; self.start_btn.setEnabled(False);self.prepare_btn.setText("生成基础数据");self.prepare_btn.setEnabled(True);self._populate_planning_choices([]); self._set_scenario_editable(True);self._refresh_parameter_actions()
        if self.user_stopping:
            saved_path=self.result_store_path
            if self.result_store:self.result_store.close(); self.result_store=None
            self.frame_cache.clear(); self.latest_full_frame = None; self.current_full_frame = None; self.pending_frame = None; self.live_render_queue.clear()
            self.summary_history.clear(); self.active_config = None; self.prepared_metadata = None
            self.planning_results.clear();self.planning_resources.clear();self.planning_evaluation.clear()
            self.result_store_path=None;self.scenario_planes=None;self.offline_planning_started_at=None
            self.run_started_at=None;self.run_elapsed_s=0.0;self.preparation_started_at=None;self.elapsed_phase="idle"; self.elapsed_label.setText("准备耗时 00:00:00");self.cache_status_label.setText("缓存 --");self.cache_status_label.setToolTip("悬停查看各模型缓存状态"); self.state_badge.setText("● 就绪"); self.alert_label.setText("告警 0")
            self.transfer_queue.clear(); self.follow_live = True; self.is_paused = False
            self.start_btn.setText("开始仿真"); self.start_btn.setEnabled(False);self.stop_btn.setEnabled(False)
            self.timeline.setValue(0); self.timeline.setRange(0,0); self.timeline.setEnabled(False)
            self.timeline_label.setText("t=0 s"); self.transfer_absolute_time="--";self._update_absolute_time_display()
            self.compute_progress.setValue(0); self.transfer_progress.setValue(0); self.status.setText(f"结果包已保存：{saved_path}" if saved_path else "等待开始")
            self._set_tree_children(self.scene_tree,[]);self._set_tree_children(self.isl_tree,[]);self._set_tree_children(self.gateway_tree,[]);self._set_tree_children(self.traffic_tree,[]);self._set_tree_children(self.rain_tree,[]);self._set_tree_children(self.results_tree,[])
            self.current_scene_node.setText(0,"当前场景（未生成）"); self._refresh_scene_preview()
            if self.web_ready: self.web.page().runJavaScript("resetScenario()")
            self.user_stopping = False
        self._reset_one_click_run()
        if restart_preparation:QTimer.singleShot(0,self.start_simulation)
        elif restart_all:QTimer.singleShot(0,self._run_all_stages)
    def stop_simulation(self):
        self._one_click_running=False;self._run_all_after_stop=False;self.regenerate_pending=False
        if self.loaded_result and self.worker is None:
            self.result_play_timer.stop(); self.result_playing=False; self.loaded_result=False; self.loaded_frame_indices=[]
            if self.result_store:self.result_store.close(); self.result_store=None
            self.frame_cache.clear(); self.current_full_frame=None; self.latest_full_frame=None; self.active_config=None;self.prepared_metadata=None; self.prepared_ready=False
            self.prepare_btn.setEnabled(True);self.start_btn.setText("开始仿真"); self.start_btn.setEnabled(False); self.stop_btn.setEnabled(False); self.timeline.setRange(0,0); self.timeline.setValue(0); self.timeline.setEnabled(False); self.timeline_label.setText("t=0 s"); self.transfer_absolute_time="--";self._update_absolute_time_display(); self.state_badge.setText("● 就绪"); self.status.setText("结果包已关闭")
            if self.web_ready:self.web.page().runJavaScript("resetScenario()")
            self._reset_one_click_run()
            return
        if self.worker:
            self.result_play_timer.stop();self.result_playing=False;self.loaded_result=False;self.loaded_frame_indices=[];self.seek_wait_index=None
            self.worker.set_seek_target(None)
            self.user_stopping = True; self.stop_btn.setEnabled(False); self.start_btn.setEnabled(False)
            self.busy_overlay.stop();self.offline_planning_started_at=None
            self.state_badge.setText("● 正在停止")
            self._sync_run_controls()
            self.worker.stop(); self.status.setText("正在结束并恢复初始状态…")
    def closeEvent(self,event):
        if not self._closing:
            self._closing=True
            self.resource_timer.stop()
            self.result_play_timer.stop()
            self.render_filter_generation+=1
            if self.render_filter_future is not None:self.render_filter_future.cancel()
            self.render_filter_executor.shutdown(wait=False,cancel_futures=True)
            self.status.setText("正在结束后台任务并退出…")
            self.setEnabled(False)
        if self.thread is not None and self.thread.isRunning():
            if self.worker:self.worker.stop()
            event.ignore()
            return
        if self.result_store is not None and self._close_store_thread is None:
            store=self.result_store;self.result_store=None
            self._close_store_thread=threading.Thread(target=store.close,name="result-store-close",daemon=True)
            self._close_store_thread.start()
        if ((self.render_filter_future is not None and not self.render_filter_future.done()) or
                (self._close_store_thread is not None and self._close_store_thread.is_alive())):
            event.ignore()
            QTimer.singleShot(100,self.close)
            return
        event.accept()
        QTimer.singleShot(0,QCoreApplication.quit)


def run_app():
    from constellation_sim.ui.startup import run_app as start
    start()


if __name__ == "__main__":
    run_app()



















