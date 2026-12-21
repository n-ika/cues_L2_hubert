#!/usr/bin/env python
#-- coding: UTF-8 --

## KOREAN IDENTIFICATION

from psychopy import visual, core, event, gui, sound
import random, time, sys, os

##### USER INPUT #####

homedir = "/Users/jessamyns/Documents/korea/per_kor/"
num_rounds = 4
stimdir = homedir + "stim/"

######################

expInfo = {'Participant':'000'}
dateStr = time.strftime("%b_%d_%H%M", time.localtime())
dlg = gui.DlgFromDict(dictionary=expInfo, title='The Experiment', fixed=[dateStr])
if dlg.OK:
    print dateStr
    clock = core.Clock()
else:
    core.quit()

#create text files to save data
fileName = expInfo['Participant']
dataFile_cat = open('results/'+fileName+'.txt', 'w')
dataFile_cat.write('sub\tfile\tvot\tf0\tclosure\tchoice\n')

##### CATEGORIZATION #####

def categorization():
    #compile lists of stimuli (randomized)
    stim = []
    files = os.listdir(stimdir)
    for file in files:
        if file[-4:] == ".wav":
            stim.append(file)
    num_stim = num_rounds*len(stim)
    win = visual.Window([1400, 800], pos=(0, 10), color = 1)
    message = visual.TextStim(win, wrapWidth=1.3, height=0.1, color=-1)
    message.setAutoDraw(True)
    #message.setText("You will hear syllables embedded in a carrier sentence:\n" + u'지금 __를 누르세요' + ".\n\nPlease listen to each sentence and decide which syllable you hear.\n\nPress " + u'ㅂ' + " for " + u'부' + ", " + u'ㅍ' + " for " + u'푸' + ", or " + u'ㅔ' + " for " + u'뿌' + "." "\nPress any key to begin.")
    message.setText("You will hear syllables embedded in a carrier sentence:\n" + u'지금  __를  누르세요' + ".\n\nPlease listen to each sentence and decide which syllable you hear (" + u'부, 푸, 뿌' +"). Press any key to begin.")
    win.flip()
    event.waitKeys()
    i = 0
    flag = 0
    while i < num_rounds:
        count = 1
        message.setText("Block " + str(i+1) + " of " + str(num_rounds) + ".\n\nPress any key to begin.")
        win.flip()
        event.waitKeys()
        random.shuffle(stim)
        for word in stim:
            if flag == 1:
                break
            message.setText(u'지금  __를  누르세요' "\n\n"+ str(count) + "/" + str(len(stim)))
            win.flip()
            # Play sound
            wav = sound.Sound(value=stimdir+word, sampleRate=44100)
            wav.play()
            allKeys = event.waitKeys(keyList=['q','v','p','escape','1'])
            for key in allKeys:
                if key =='q':
                    choice="len"
                elif key=="v":
                    choice="asp"
                elif key == "p":
                    choice = "for"
                elif key=="escape":
                    core.quit()
                elif key=="1":
                    flag = 1
                parts = word.split('_')
                vot = parts[1]
                f0 = parts[2]
                closure = (parts[3])[:-4]
                dataFile_cat.write(fileName + '\t' + word+'\t'+vot+'\t'+f0+'\t'+closure+'\t'+choice+'\n')
                core.wait(0.5)
                count += 1
        i += 1

categorization()

win = visual.Window([1400, 800], pos=(0, 10), color = 1)
message = visual.TextStim(win, wrapWidth=1.3, height=0.1, color=-1)
message.setAutoDraw(True)
message.setText(u'감사합니다!')
win.flip()
event.waitKeys()