import cv2
import pickle
import numpy as np
import os

if not os.path.exists('data/'):
    os.makedirs('data/')  #just for checking if the data folder exist or not

video=cv2.VideoCapture(0)  #to use webcam if we use 1 instead of 0 it goes to 2nd web cam and so on
facedetect=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml') #trained model for face detection by open cv
faces_data=[]

i=0
name=input("Enter your name:")
framesTotal=101 #numbe rof frames of per face to register
captureAfterFrame=2  #as frames is 51 and 2 is second so 25 images would be clicked

while True:
    ret,frame=video.read()   #video to frames
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)  #bgr to gray
    faces=facedetect.detectMultiScale(gray,1.3,5)
    for(x,y,w,h)in faces: #dimesions of the frame
         crop_img=frame[y:y+h,x:x+w]
         resized_img=cv2.resize(crop_img,(50,50))  #50 50 pixel
         if len(faces_data)<=framesTotal and i%captureAfterFrame==0:
             faces_data.append(resized_img)
         i=i+1
         cv2.putText(frame,str(len(faces_data)),(50,50),cv2.FONT_HERSHEY_COMPLEX, 1,(50,50,255),1)
         cv2.rectangle(frame,(x,y),(x+w,y+h),(50,50,255),1)   #creating a rectangle around the face

    cv2.imshow('frame',frame)
    
    k=cv2.waitKey(1)
    if k==ord('q') or len(faces_data)>=framesTotal:
        break


video.release()
cv2.destroyAllWindows()

faces_data=np.asarray(faces_data)
faces_data=faces_data.reshape((framesTotal,-1)) #converting faces into string 
print(faces_data)

#names data
if 'names.pkl'not in os.listdir('data/'):
    names=[name]*framesTotal   #adhar is stored in names
    with open('data/names.pkl','wb')as f:
        pickle.dump(names,f)    #entering a new set of data

else:
    with open('data/names.pkl','rb')as f:
        names=pickle.load(f)  #load the previous data form the data file
    names=names+[name]*framesTotal
    with open('data/names.pkl','wb')as f:   #append the data with the new data
        pickle.dump(names,f )
 
# same with the faces
if 'faces_data.pkl' not in os.listdir('data/'):
    with open ('data/faces_data.pkl','wb')as f:
        pickle.dump(faces_data,f)
else:
    with open('data/faces_data.pkl','rb')as f:
        faces=pickle.load(f)
    faces=np.append(faces,faces_data,axis=0)
    with open('data/faces_data.pkl','wb') as f:
        pickle.dump(faces,f)
